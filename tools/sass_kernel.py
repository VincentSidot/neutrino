#!/usr/bin/env python3
"""Instruction mix and loops of kernels in `cuobjdump -sass` listings.

Usage:
    tools/sass_kernel.py zig-out/kernels_inkling2_mini_*.sass \
        --symbol inkling_2_mini_v4_o8 [--symbol ...] [--print-loops]

For each requested function: the number of SASS instructions, a histogram by
opcode class (global loads by their exact width modifiers, shared and local
loads, local and global stores, shuffles, float and integer arithmetic,
conversions, branches, ...), then every loop (a backward branch: target
address below the branch's own), innermost first, with its address range,
its instruction count and the same histogram restricted to its body.

Every instruction falls in exactly one class; "other" holds the rest, and the
classes add up to the total (checked and printed).

Standard library only. The listings are large: the files are streamed and
only the requested functions are kept in memory.
"""

import argparse
import re
import sys
from collections import Counter, OrderedDict

FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")
INSN_RE = re.compile(r"^\s*/\*([0-9a-fA-F]{4,})\*/\s+(.*?)\s*;\s*(/\*.*\*/)?\s*$")
PRED_RE = re.compile(r"^@!?U?P[T0-9]+\s+")
TARGET_RE = re.compile(r"(0x[0-9a-fA-F]+)\s*$")

# Classes whose exact mnemonics (opcode with all modifiers) are reported.
BY_MNEMONIC = OrderedDict(
    [
        ("LDG", "global loads"),
        ("LD", "generic loads"),
        ("LDS", "shared loads"),
        ("LDSM", "shared matrix loads"),
        ("LDL", "local loads (spills / stack)"),
        ("STL", "local stores (spills / stack)"),
        ("STG", "global stores"),
        ("STS", "shared stores"),
        ("ST", "generic stores"),
        ("LDC", "constant loads"),
        ("I2F", "int -> float"),
        ("I2FP", "int -> float (sm_86 I2FP form)"),
        ("F2F", "float -> float"),
        ("F2I", "float -> int"),
        ("F2FP", "float pack / convert"),
    ]
)

# Classes counted by opcode prefix only (first dot-separated token).
BY_OPCODE = OrderedDict(
    [
        ("SHFL", "warp shuffles"),
        ("FFMA", "float fused multiply-add"),
        ("FMUL", "float multiply"),
        ("FADD", "float add"),
        ("HADD2", "half add (HADD2.F32 is the f16 -> f32 conversion)"),
        ("IDP", "integer dot product (dp4a)"),
        ("IMAD", "integer multiply-add (also used as move/shift)"),
        ("PRMT", "byte permute"),
        ("LOP3", "logic"),
        ("SHF", "funnel shift"),
        ("IADD3", "integer add"),
        ("LEA", "address arithmetic"),
        ("ISETP", "integer compare"),
        ("BRA", "branches"),
        ("BRX", "branches"),
        ("JMP", "branches"),
        ("JMX", "branches"),
        ("CALL", "branches"),
        ("RET", "branches"),
        ("EXIT", "branches"),
        ("BSSY", "convergence barriers"),
        ("BSYNC", "convergence barriers"),
        ("WARPSYNC", "convergence barriers"),
        ("BAR", "CTA barriers"),
        ("NOP", "padding"),
    ]
)


def classify(opcode):
    """(class key, mnemonic shown) of one opcode with its modifiers."""
    base = opcode.split(".", 1)[0]
    if base in BY_MNEMONIC:
        return base, opcode
    if base in BY_OPCODE:
        return base, base
    return "other", base


def parse_files(paths, wanted):
    """{symbol: [(address, opcode, text)]} for the wanted symbols."""
    found = {}
    for path in paths:
        current = None
        with open(path, "r", errors="replace") as handle:
            for line in handle:
                match = FUNC_RE.match(line)
                if match:
                    name = match.group(1)
                    current = name if name in wanted and name not in found else None
                    if current is not None:
                        found[current] = []
                    continue
                if current is None:
                    continue
                if line.lstrip().startswith(".........."):
                    current = None
                    continue
                match = INSN_RE.match(line)
                if not match:
                    continue
                text = match.group(2).strip()
                body = PRED_RE.sub("", text)
                opcode = body.split()[0] if body else ""
                found[current].append((int(match.group(1), 16), opcode, text))
        if len(found) == len(wanted):
            break
    return found


def histogram(insns):
    """Counter of (class, mnemonic)."""
    counts = Counter()
    for _, opcode, _ in insns:
        counts[classify(opcode)] += 1
    return counts


def format_histogram(counts, indent="  "):
    lines = []
    total = sum(counts.values())
    by_class = Counter()
    for (cls, _), count in counts.items():
        by_class[cls] += count
    ordered = list(BY_MNEMONIC) + [key for key in BY_OPCODE] + ["other"]
    for cls in ordered:
        if by_class[cls] == 0:
            continue
        if cls in BY_MNEMONIC:
            label = BY_MNEMONIC[cls]
            lines.append(f"{indent}{cls:<9} {by_class[cls]:>6}   {label}")
            for (key, mnem), count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0][1])):
                if key == cls:
                    lines.append(f"{indent}    {mnem:<28} {count:>6}")
        elif cls == "other":
            mnems = sorted(((m, c) for (k, m), c in counts.items() if k == "other"), key=lambda mc: (-mc[1], mc[0]))
            shown = ", ".join(f"{m} {c}" for m, c in mnems[:12])
            more = "" if len(mnems) <= 12 else f", ... ({len(mnems) - 12} more opcodes)"
            lines.append(f"{indent}{'other':<9} {by_class[cls]:>6}   {shown}{more}")
        else:
            label = BY_OPCODE[cls]
            lines.append(f"{indent}{cls:<9} {by_class[cls]:>6}   {label}")
    class_sum = sum(by_class.values())
    status = "OK" if class_sum == total else "MISMATCH"
    lines.append(f"{indent}check: classes add up to {class_sum}, total {total}: {status}")
    return lines, class_sum == total


def find_loops(insns):
    """Loops by header address: {header: [branch addresses]}, from backward
    branches. A self-branch (the end-of-function trap) is not a loop."""
    loops = {}
    for addr, opcode, text in insns:
        base = opcode.split(".", 1)[0]
        if base not in ("BRA", "JMP", "BRX", "JMX"):
            continue
        match = TARGET_RE.search(text)
        if not match:
            continue
        target = int(match.group(1), 16)
        if target < addr:
            loops.setdefault(target, []).append(addr)
    result = []
    for header, branches in loops.items():
        result.append((header, max(branches), sorted(branches)))
    return result


REG_RE = re.compile(r"\bR(\d+)(\.64|\.128)?")
LOAD_BASES = ("LDG", "LDS", "LDL", "LD", "LDC", "LDSM")
STORE_BASES = ("STG", "STS", "STL", "ST", "RED", "ATOM", "ATOMG", "ATOMS")


def regs_of(token, width=1):
    """Register numbers named by one operand (a .64 address names two)."""
    found = []
    for match in REG_RE.finditer(token):
        count = 2 if match.group(2) == ".64" else 4 if match.group(2) == ".128" else width
        found.extend(range(int(match.group(1)), int(match.group(1)) + count))
    return found


def load_width(opcode):
    """Registers written by a load."""
    if ".128" in opcode:
        return 4
    if ".64" in opcode:
        return 2
    return 1


def load_waves(body):
    """Static estimate of how a thread's loads in a straight-line body are
    serialised: in-order issue; an instruction that reads (or overwrites) a
    register an outstanding load writes waits for it, and is taken to wait
    for every load issued so far. Returns the number of loads issued between
    consecutive waits (a 'wave') and the addresses of the waits."""
    pending = set()
    waves = []
    stalls = []
    issued = 0
    for addr, opcode, text in body:
        base = opcode.split(".", 1)[0]
        split = PRED_RE.sub("", text).split(None, 1)
        operands = split[1] if len(split) > 1 else ""
        parts = [part.strip() for part in operands.split(",")]
        if base in STORE_BASES or base in ("BRA", "EXIT", "BAR"):
            reads, writes = [r for part in parts for r in regs_of(part)], []
        else:
            reads = [r for part in parts[1:] for r in regs_of(part)]
            writes = regs_of(parts[0], load_width(opcode) if base in LOAD_BASES else 1) if parts and parts[0] else []
        if pending and (pending & set(reads) or pending & set(writes)):
            waves.append(issued)
            stalls.append(addr)
            pending = set()
            issued = 0
        if base in LOAD_BASES:
            pending |= set(writes)
            issued += 1
    if issued:
        waves.append(issued)
    return waves, stalls


def report(name, insns, print_loops):
    out = []
    ok = True
    out.append(f"== {name}")
    out.append(f"  instructions: {len(insns)}")
    lines, good = format_histogram(histogram(insns))
    ok &= good
    out.extend(lines)
    loops = find_loops(insns)
    if not loops:
        out.append("  loops: none (no backward branch)")
        return out, ok

    def depth(loop):
        return sum(1 for other in loops if other[0] != loop[0] and other[0] <= loop[0] and loop[1] <= other[1])

    def inner(loop):
        return sum(1 for other in loops if other[0] != loop[0] and loop[0] <= other[0] and other[1] <= loop[1])

    ordered = sorted(loops, key=lambda lp: (-depth(lp), lp[1] - lp[0], lp[0]))
    out.append(f"  loops: {len(loops)} (innermost first)")
    for header, end, branches in ordered:
        body = [insn for insn in insns if header <= insn[0] <= end]
        back = ", ".join(f"{b:#06x}" for b in branches)
        out.append(
            f"  -- loop {header:#06x}..{end:#06x}: {len(body)} instructions, "
            f"nesting depth {depth((header, end, branches))}, loops inside {inner((header, end, branches))}, "
            f"back-edge(s) at {back}"
        )
        lines, good = format_histogram(histogram(body), indent="     ")
        ok &= good
        out.extend(lines)
        if inner((header, end, branches)) == 0:
            waves, stalls = load_waves(body)
            out.append(
                f"     load waves (static estimate, body read straight through): {len(waves)} waves of "
                f"{'+'.join(str(w) for w in waves) or '0'} loads; waits at "
                f"{', '.join(f'{a:#06x}' for a in stalls) or 'none'}"
            )
        if print_loops and inner((header, end, branches)) == 0:
            for addr, _, text in body:
                out.append(f"     /*{addr:04x}*/ {text} ;")
    return out, ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="cuobjdump -sass listings")
    parser.add_argument("--symbol", action="append", required=True, help="function name (repeatable)")
    parser.add_argument("--print-loops", action="store_true", help="also print the SASS of innermost loop bodies")
    parser.add_argument("--print-function", action="store_true", help="also print the whole function, without encodings")
    args = parser.parse_args()

    wanted = set(args.symbol)
    found = parse_files(args.files, wanted)
    status = 0
    for name in args.symbol:
        if name not in found:
            print(f"== {name}\n  not found in the given listings", file=sys.stderr)
            status = 1
            continue
        lines, ok = report(name, found[name], args.print_loops)
        print("\n".join(lines))
        if args.print_function:
            print(f"  -- function {name}")
            for addr, _, text in found[name]:
                print(f"     /*{addr:04x}*/ {text} ;")
        if not ok:
            status = 2
    sys.exit(status)


if __name__ == "__main__":
    main()
