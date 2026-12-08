#!/usr/bin/env python3
"""Reading the machine code of the kernels against their source.

    kernels.py lines [--model inkling2_mini]
    kernels.py show SYMBOL [--insns] [--top N]
    kernels.py occupancy [REGEX]
    kernels.py diff SYMBOL A.sass B.sass
    kernels.py list LISTING [REGEX]

`lines` builds the kernels with their source line directives
(`zig build ptx -Dkernel-lines=true`), cuts the debug sections `ptxas` does
not take at -O3, assembles with `-lineinfo` and disassembles with
`nvdisasm -g`: one listing per kernel module in `zig-out/lines/`, every
instruction under the source line it comes from, and the registers each
kernel takes. The line is that of the innermost inlined function: an
instruction of a fused kernel points at the body that asked for it, not at
the stage that called the body.

`show` prints one kernel that way: its registers, then, in address order,
each run of instructions with its source line and what the run is made of
(loads by width, stores, barriers, arithmetic). `--insns` adds the
instructions, `--top` the source lines that weigh most.

`occupancy` lists the kernels of the fused plan with their registers and
what an SM of this card holds of them: CTAs (limited by 65536 registers,
1536 threads, 16 CTAs and 100 KB of shared memory per SM) and threads. It
assembles the kernels a harness embeds (`zig build sass`, with the build
options given in `--zig`) and reads those, not the annotated ones: with line information `ptxas` orders the instructions of
about one kernel in nine differently, and their registers change with it.
The annotated listings say where instructions come from; counts, load waves
and registers are read on the embedded code (`sass_kernel.py`).

`diff` sets one kernel of two listings side by side (instruction classes,
loops, load waves): what a change did to the code. `list` names the
functions of any listing with their sizes; with
`cuobjdump -sass libggml-cuda.so > llama.sass` it is how llama.cpp's
kernels are found, and `sass_kernel.py` reads them like ours.

Listings of `cuobjdump -sass` and of `nvdisasm` are both read. Standard
library only. Run from the repository root.
"""
import argparse
import concurrent.futures
import glob
import os
import re
import subprocess
import sys
from collections import Counter, OrderedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sass_kernel  # noqa: E402

LINES_DIR = "zig-out/lines"
SM_REGISTERS, SM_THREADS, SM_CTAS, SM_SHARED = 65536, 1536, 16, 100 * 1024

TYPE_RE = re.compile(r"^\s*\.type\s+(\S+),@function")
REGISTERS_RE = re.compile(r"SHI_REGISTERS=(\d+)")
LINE_RE = re.compile(r'^\s*//## File "([^"]+)", line (\d+)')
LABEL_RE = re.compile(r"^(\.L_x_\d+):")
TARGET_LABEL_RE = re.compile(r"`\((\.L_x_\d+)\)")
CUOBJ_FUNC_RE = sass_kernel.FUNC_RE


def tool(name):
    for directory in os.environ.get("PATH", "").split(os.pathsep) + ["/opt/cuda/bin", "/usr/bin"]:
        path = os.path.join(directory, name)
        if os.access(path, os.X_OK):
            return path
    sys.exit(f"{name} not found")


def parse_listing(path, wanted=None):
    """{symbol: {"registers": n or None, "insns": [(address, opcode, text, (file, line) or None)]}} of a listing in either format."""
    found = OrderedDict()
    current = None
    registers = None
    where = None
    # nvdisasm names branch targets by label; the loops are found by address.
    labels = {}
    pending = []
    with open(path, errors="replace") as handle:
        for line in handle:
            match = CUOBJ_FUNC_RE.match(line) or TYPE_RE.match(line)
            if match:
                name = match.group(1)
                # nvdisasm lists the slow paths a kernel calls (square root,
                # division) as functions of their own behind it; cuobjdump
                # keeps them in the kernel. They are the kernel's.
                if name.startswith("$") and current is not None:
                    continue
                current = None
                if wanted is None or name in wanted:
                    current = found.setdefault(name, {"registers": registers, "insns": [], "labels": {}})
                    labels = current["labels"]
                    pending = []
                where = None
                continue
            match = LABEL_RE.match(line)
            if match and current is not None:
                pending.append(match.group(1))
                continue
            match = REGISTERS_RE.search(line)
            if match:
                registers = int(match.group(1))
                continue
            if current is None:
                continue
            match = LINE_RE.match(line)
            if match:
                where = (match.group(1), int(match.group(2)))
                continue
            match = sass_kernel.INSN_RE.match(line)
            if match:
                text = match.group(2).strip()
                body = sass_kernel.PRED_RE.sub("", text)
                address = int(match.group(1), 16)
                for label in pending:
                    labels[label] = address
                pending = []
                current["insns"].append((address, body.split()[0] if body else "", text, where))
    for kernel in found.values():
        known = kernel.pop("labels")
        if known:
            kernel["insns"] = [
                (address, opcode, TARGET_LABEL_RE.sub(lambda m: f"{known[m.group(1)]:#06x}" if m.group(1) in known else m.group(0), text), where)
                for address, opcode, text, where in kernel["insns"]
            ]
    return found


def find_symbol(symbol, paths):
    for path in paths:
        with open(path, errors="replace") as handle:
            text = handle.read()
        if re.search(rf"\.type\s+{re.escape(symbol)},@function|Function : {re.escape(symbol)}\s", text):
            return parse_listing(path, {symbol})[symbol], path
    sys.exit(f"{symbol}: not in {', '.join(paths) or 'any listing (run `kernels.py lines` first)'}")


def annotate(ptx):
    """PTX with debug sections -> cubin assembled with line information -> annotated listing."""
    base = ptx.removesuffix(".ptx")
    text = open(ptx, errors="replace").read()
    cut = text.find("\t.section\t.debug")
    if cut >= 0:
        text = text[:cut]
    text = re.sub(r"^(\.target [^\n]*?), debug", r"\1", text, count=1, flags=re.M)
    with open(base + ".loc.ptx", "w") as out:
        out.write(text)
    subprocess.run([tool("ptxas"), "--gpu-name", "sm_86", "-O3", "-lineinfo", base + ".loc.ptx", "-o", base + ".cubin"], check=True)
    with open(base + ".lines.sass", "w") as out:
        subprocess.run([tool("nvdisasm"), "-g", "-c", base + ".cubin"], stdout=out, check=True)
    os.remove(base + ".loc.ptx")
    os.remove(ptx)
    return base + ".lines.sass"


def cmd_lines(args):
    subprocess.run(["zig", "build", "ptx", f"-Dtarget-model={args.model}", "-Dkernel-lines=true", "-p", LINES_DIR] + args.zig.split(), check=True)
    sources = sorted(glob.glob(os.path.join(LINES_DIR, f"kernels_{args.model}*.ptx")))
    if not sources:
        sys.exit(f"no PTX of {args.model} in {LINES_DIR}")
    for other in glob.glob(os.path.join(LINES_DIR, "kernels_*.ptx")):
        if other not in sources:
            os.remove(other)
    with concurrent.futures.ThreadPoolExecutor() as pool:
        for listing in pool.map(annotate, sources):
            print(listing)


def describe(insns):
    """What a run of instructions is made of, in a few words."""
    counts = Counter()
    for _, opcode, _, _ in insns:
        cls, mnemonic = sass_kernel.classify(opcode)
        counts[mnemonic if cls in sass_kernel.BY_MNEMONIC else cls] += 1
    order = sorted(counts.items(), key=lambda item: (not item[0].startswith(("LD", "ST", "BAR", "MEMBAR", "ATOM")), -item[1]))
    return ", ".join(f"{name} {count}" if count > 1 else name for name, count in order[:9]) + (", ..." if len(order) > 9 else "")


def source_text(cache, where):
    if where is None:
        return "(no line)"
    path, line = where
    if path not in cache:
        try:
            cache[path] = open(path, errors="replace").read().splitlines()
        except OSError:
            cache[path] = []
    lines = cache[path]
    text = lines[line - 1].strip() if 0 < line <= len(lines) else ""
    return f"{os.path.relpath(path) if os.path.isabs(path) else path}:{line}  {text}"


def cmd_show(args):
    kernel, path = find_symbol(args.symbol, sorted(glob.glob(os.path.join(LINES_DIR, "*.lines.sass"))))
    insns = kernel["insns"]
    print(f"{args.symbol}: {len(insns)} instructions, {kernel['registers']} registers in the annotated build  ({path})")
    # The annotated build is not always the code a harness embeds.
    for listing in sorted(glob.glob("zig-out/kernels_*.sass")):
        embedded = parse_listing(listing, {args.symbol}).get(args.symbol)
        if embedded is None:
            continue
        ours, theirs = [insn[1] for insn in insns], [insn[1] for insn in embedded["insns"]]
        if ours == theirs:
            print(f"the same sequence of instructions as in {listing}")
        elif Counter(ours) == Counter(theirs):
            print(f"the instructions of {listing}, some in another order: line information moved them")
        else:
            print(f"NOT the instructions of {listing} ({len(theirs)} there): read that listing with sass_kernel.py for counts and load waves")
        break
    cache = {}
    if args.top:
        by_line = OrderedDict()
        for insn in insns:
            by_line.setdefault(insn[3], []).append(insn)
        print(f"the {args.top} source lines with the most instructions:")
        for where, group in sorted(by_line.items(), key=lambda item: -len(item[1]))[: args.top]:
            print(f"  {len(group):5d}  {source_text(cache, where)[:150]}")
            print(f"         {describe(group)}")
        return
    run = []
    for insn in insns + [None]:
        if insn is not None and (not run or insn[3] == run[0][3]):
            run.append(insn)
            continue
        if run:
            print(f"/*{run[0][0]:04x}*/ {len(run):4d}  {source_text(cache, run[0][3])[:150]}")
            print(f"              {describe(run)}")
            if args.insns:
                for address, _, text, _ in run:
                    print(f"              /*{address:04x}*/ {text} ;")
        run = [insn] if insn is not None else []


NO_RESULT = ("ST", "BRA", "BSSY", "BSYNC", "EXIT", "RET", "NOP", "BAR", "MEMBAR", "ERRBAR", "CCTL", "WARPSYNC", "KILL", "BREAK", "BPT", "YIELD")
REGISTER = re.compile(r"\bR(\d+)(\.64)?")


def operands(opcode, text):
    """(registers written, registers read, conditional) of one instruction."""
    conditional = text.lstrip().startswith("@")
    body = text.split(opcode, 1)[1] if opcode in text else text
    first = body.split(",", 1)[0].strip()
    written, read = [], []
    found = list(REGISTER.finditer(body))
    target = REGISTER.fullmatch(first.replace(".reuse", "")) if not opcode.startswith(NO_RESULT) else None
    width = 1
    if target:
        if ".128" in opcode:
            width = 4
        elif ".64" in opcode or ".WIDE" in opcode or opcode.startswith(("DADD", "DMUL", "DFMA", "F2F.F64")):
            width = 2
        written = [int(target.group(1)) + k for k in range(width)]
    for index, match in enumerate(found):
        if target and index == 0:
            continue
        base = int(match.group(1))
        read.append(base)
        if match.group(2):
            read.append(base + 1)
    return written, read, conditional


def cmd_pressure(args):
    kernel, path = find_symbol(args.symbol, sorted(glob.glob(os.path.join(LINES_DIR, "*.lines.sass"))))
    insns = kernel["insns"]
    index_of = {address: index for index, (address, _, _, _) in enumerate(insns)}
    parsed = [operands(opcode, text) for _, opcode, text, _ in insns]
    # Where control goes behind each instruction.
    follows = []
    for index, (_, opcode, text, _) in enumerate(insns):
        nexts = []
        conditional = text.lstrip().startswith("@")
        leaves = opcode.startswith(("EXIT", "RET"))
        jump = re.search(r"\bBRA\s+(0x[0-9a-f]+)", text)
        if jump and int(jump.group(1), 16) in index_of:
            nexts.append(index_of[int(jump.group(1), 16)])
        if (not jump and not leaves) or conditional:
            if index + 1 < len(insns):
                nexts.append(index + 1)
        follows.append(nexts)
    # Registers whose value is still needed before each instruction.
    live_in = [frozenset()] * len(insns)
    changed = True
    while changed:
        changed = False
        for index in range(len(insns) - 1, -1, -1):
            written, read, conditional = parsed[index]
            out = frozenset().union(*(live_in[n] for n in follows[index])) if follows[index] else frozenset()
            # A write under a predicate leaves the old value where the predicate fails.
            now = (out if conditional else out - frozenset(written)) | frozenset(read)
            if now != live_in[index]:
                live_in[index] = now
                changed = True
    counts = [len(live) for live in live_in]
    peak = max(range(len(insns)), key=lambda index: counts[index])
    print(f"{args.symbol}: {len(insns)} instructions, {kernel['registers']} registers allocated in the annotated build; "
          f"at most {counts[peak]} values needed at once, first at /*{insns[peak][0]:04x}*/  ({path})")
    cache = {}
    # Where each needed value was last written before the peak, by source line.
    last_write = {}
    for index in range(peak):
        for register in parsed[index][0]:
            last_write[register] = insns[index][3]
    origin = Counter(last_write.get(register) for register in live_in[peak])
    print(f"the {counts[peak]} values needed there, by the source line that made them:")
    for where, count in origin.most_common():
        print(f"  {count:4d}  {source_text(cache, where)[:140] if where else '(the kernel arguments, or made behind a jump)'}")
    # How the need moves along the kernel: the highest it gets within each source line.
    by_line = OrderedDict()
    for index, (_, _, _, where) in enumerate(insns):
        entry = by_line.setdefault(where, [0, index])
        entry[0] = max(entry[0], counts[index])
    print("the source lines where the most values are needed at once:")
    for where, (most, _) in sorted(by_line.items(), key=lambda item: -item[1][0])[: args.top]:
        print(f"  {most:4d}  {source_text(cache, where)[:140]}")
    if args.profile:
        print("values needed along the kernel (one line per 64 instructions):")
        for start in range(0, len(insns), 64):
            chunk = counts[start : start + 64]
            where = insns[start][3]
            print(f"  /*{insns[start][0]:04x}*/ {min(chunk):3d} to {max(chunk):3d}  {source_text(cache, where)[:110]}")


def cmd_occupancy(args):
    # Assembled here, with the options asked for: `zig build` alone leaves
    # the `.cubin` of an earlier build in place, and the table then
    # describes other kernels than the ones meant (it did, 2026-11-25).
    for path in glob.glob(f"zig-out/kernels_{args.model}*.cubin"):
        os.remove(path)
    subprocess.run(["zig", "build", "sass", f"-Dtarget-model={args.model}"] + args.zig.split(), check=True)
    listing = subprocess.run(["zig", "build", "run", f"-Dtarget-model={args.model}"] + args.zig.split() + ["--", "kernels"], capture_output=True, text=True, check=True).stdout
    # From the kernels a harness embeds, not from the annotated build: line
    # information moves instructions in one kernel in nine and the register
    # counts with them.
    registers = {}
    cubins = sorted(glob.glob(f"zig-out/kernels_{args.model}*.cubin"))
    if not cubins:
        sys.exit("no assembled kernels in zig-out/: run `zig build sass` first")
    for path in cubins:
        dump = subprocess.run([tool("cuobjdump"), "-elf", path], capture_output=True, text=True).stdout
        for name, count in re.findall(r"function: (\S+?)\(0x[0-9a-f]+\)\s+register count: (\d+)", dump):
            registers[name] = int(count)
    pattern = re.compile(args.pattern) if args.pattern else None
    groups = OrderedDict()
    for line in listing.splitlines()[1:]:
        fields = line.split()
        if len(fields) < 6 or not re.search(r"_p\d+$", fields[0]) or fields[0] not in registers:
            continue
        symbol, operation, lanes, scratch = fields[0], fields[2], int(fields[3]), int(fields[5])
        if pattern and not pattern.search(operation):
            continue
        groups.setdefault((operation, lanes, scratch), []).append(registers[symbol])
    print(f"{'operation':<28} {'kernels':>7} {'lanes':>5} {'registers':>11} {'CTAs/SM':>8} {'threads/SM':>12}  limited by")
    for (operation, lanes, scratch), counts in groups.items():
        low, high = min(counts), max(counts)

        def held(count):
            limits = {"registers": SM_REGISTERS // (lanes * count), "threads": SM_THREADS // lanes, "CTAs": SM_CTAS}
            if scratch:
                limits["shared memory"] = SM_SHARED // scratch
            ctas = min(limits.values())
            return ctas, ", ".join(name for name, value in limits.items() if value == ctas)

        # The kernels with the most registers hold the fewest CTAs.
        fewest, by = held(high)
        most, _ = held(low)
        shown = f"{low}" if low == high else f"{low} to {high}"
        ctas = f"{fewest}" if fewest == most else f"{fewest} to {most}"
        threads = f"{fewest * lanes}" if fewest == most else f"{fewest * lanes} to {most * lanes}"
        note = "" if ".." not in operation else "  (a sequence: its grid is one CTA of 32 threads per SM)"
        if fewest != most:
            note += f"  ({sum(1 for count in counts if held(count)[0] == fewest)} of {len(counts)} kernels hold {fewest})"
        print(f"{operation:<28} {len(counts):>7} {lanes:>5} {shown:>11} {ctas:>8} {threads:>12}  {by}{note}")


def summary(kernel):
    insns = [(address, opcode, text) for address, opcode, text, _ in kernel["insns"]]
    counts = Counter()
    for (cls, mnemonic), count in sass_kernel.histogram(insns).items():
        counts[mnemonic if cls in sass_kernel.BY_MNEMONIC else cls] += count
    loops = []
    found = sass_kernel.find_loops(insns)
    for header, end, _ in sorted(found, key=lambda loop: loop[0]):
        if any(other[0] != header and header <= other[0] and other[1] <= end for other in found):
            continue
        body = [insn for insn in insns if header <= insn[0] <= end]
        waves, _ = sass_kernel.load_waves(body)
        loops.append((len(body), waves))
    return counts, loops


def cmd_diff(args):
    a, _ = find_symbol(args.symbol, [args.a])
    b, _ = find_symbol(args.symbol, [args.b])
    print(f"{args.symbol}: {len(a['insns'])} instructions, {a['registers']} registers  ->  {len(b['insns'])} instructions, {b['registers']} registers")
    counts_a, loops_a = summary(a)
    counts_b, loops_b = summary(b)
    for name in sorted(set(counts_a) | set(counts_b), key=lambda key: -abs(counts_b[key] - counts_a[key])):
        if counts_a[name] != counts_b[name]:
            print(f"  {name:<28} {counts_a[name]:>6} -> {counts_b[name]:<6} ({counts_b[name] - counts_a[name]:+d})")
    if counts_a == counts_b:
        print("  the same instructions, class by class")
    for label, loops in (("before", loops_a), ("after", loops_b)):
        print(f"  innermost loops {label}:")
        for size, waves in loops:
            print(f"    {size:5d} instructions, load waves {'+'.join(str(w) for w in waves) or '0'}")


def cmd_list(args):
    pattern = re.compile(args.pattern) if args.pattern else None
    kernels = parse_listing(args.listing)
    names = list(kernels)
    demangled = names
    try:
        demangled = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True, check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        pass
    for name, shown in zip(names, demangled):
        if pattern and not (pattern.search(name) or pattern.search(shown)):
            continue
        registers = kernels[name]["registers"]
        print(f"{len(kernels[name]['insns']):6d}  {'' if registers is None else str(registers) + ' reg  '}{name}" + (f"   {shown[:110]}" if shown != name else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    lines = commands.add_parser("lines", help="build the annotated listings")
    lines.add_argument("--model", default="inkling2_mini")
    lines.add_argument("--zig", default="", help="options of the build, e.g. --zig=-Dmax-rows=4")
    lines.set_defaults(run=cmd_lines)
    show = commands.add_parser("show", help="one kernel against its source")
    show.add_argument("symbol")
    show.add_argument("--insns", action="store_true", help="print the instructions too")
    show.add_argument("--top", type=int, default=0, help="only the N source lines with the most instructions")
    show.set_defaults(run=cmd_show)
    pressure = commands.add_parser("pressure", help="where a kernel needs the most registers at once")
    pressure.add_argument("symbol")
    pressure.add_argument("--top", type=int, default=12, help="source lines to list")
    pressure.add_argument("--profile", action="store_true", help="also the need along the kernel, 64 instructions at a time")
    pressure.set_defaults(run=cmd_pressure)
    occupancy = commands.add_parser("occupancy", help="registers of the fused plan's kernels and what an SM holds of them")
    occupancy.add_argument("pattern", nargs="?", help="regular expression on the operation name")
    occupancy.add_argument("--model", default="inkling2_mini")
    occupancy.add_argument("--zig", default="", help="options of the build, e.g. --zig=-Dmax-rows=4")
    occupancy.set_defaults(run=cmd_occupancy)
    diff = commands.add_parser("diff", help="one kernel in two listings")
    diff.add_argument("symbol")
    diff.add_argument("a")
    diff.add_argument("b")
    diff.set_defaults(run=cmd_diff)
    lister = commands.add_parser("list", help="functions of a listing and their sizes")
    lister.add_argument("listing")
    lister.add_argument("pattern", nargs="?")
    lister.set_defaults(run=cmd_list)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
