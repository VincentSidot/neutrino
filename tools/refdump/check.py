#!/usr/bin/env python3
"""Validate refdump output directories (format 1).

    python3 tools/refdump/check.py [ROOT_OR_DUMP_DIR ...] [--prompts DIR] [--compare]

Each argument is either one dump directory (holding manifest.json) or a root
searched recursively for them; the default root is
~/.local/share/neutrino/ref/inkling2_mini_ud_iq4_xs. A dump directory is named
after its prompt; its token list must equal ref/prompts/<prompt>.tokens.

Exit status 0 when every manifest passes. --compare also prints how far the
logits of each reference are from the `cuda` reference for the same prompt
(informative, never a failure).
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DEFAULT_ROOT = os.path.expanduser("~/.local/share/neutrino/ref/inkling2_mini_ud_iq4_xs")

VOCAB = 200058
ALIGN = 64
# Execution order of the 48 cache slots: prelude 0..5, three passes over the
# core [6, 18) (slots 6..17, 24..35, 36..47), then the coda 18..23.
SLOT_ORDER = list(range(0, 18)) + list(range(24, 48)) + list(range(18, 24))
LAYER_NAMES = {"embd", "l_out", "result_norm", "result_output"}
REQUIRED_NAMED = [
    ("embd",), ("Qcur",), ("Kcur",), ("Vcur",), ("Rcur",), ("kq_b",), ("kqv_out",), ("ffn_inp",),
    ("ffn_moe_logits",), ("ffn_moe_topk", "ffn_moe_argsort"), ("ffn_moe_out",), ("ffn_out",), ("l_out",),
    ("result_norm",), ("result_output",),
]
# bytes per element for the types refdump can meet unquantised
ELEM = {"f32": 4, "f16": 2, "bf16": 2, "i32": 4, "i16": 2, "i8": 1, "i64": 8, "f64": 8}


def base_name(entry):
    name = entry["name"].split(" (")[0]
    if entry["slot"] >= 0:
        suffix = "-%d" % entry["slot"]
        if not name.endswith(suffix):
            return None
        return name[: -len(suffix)]
    return name


def read_tokens(path):
    with open(path) as f:
        return [int(line) for line in f if line.strip()]


def check_dump(d, prompts_dir):
    errors, notes = [], []
    with open(os.path.join(d, "manifest.json")) as f:
        m = json.load(f)
    prompt = os.path.basename(os.path.normpath(d))
    taps = m.get("taps")

    def err(msg):
        errors.append(msg)

    for key, want in (("format", 1), ("flash_attn", True), ("kv_type", "f16")):
        if m.get(key) != want:
            err("%s is %r, expected %r" % (key, m.get(key), want))
    for key in ("model_file", "header_sha256", "llama_cpp_commit", "backend", "fusion", "n_ctx", "mode", "taps",
                "tokens", "logits", "tensors"):
        if key not in m:
            err("missing key %s" % key)
    if errors:
        return errors, notes
    if len(m["header_sha256"]) != 64:
        err("header_sha256 is not 64 hex digits")
    if taps == "all" and m["fusion"] is not False:
        err("taps all but fusion is %r" % m["fusion"])
    if taps in ("named", "layers") and m["fusion"] not in (False, "partial"):
        err("taps %s but fusion is %r" % (taps, m["fusion"]))
    if taps == "none" and m["fusion"] not in (True, False):
        err("taps none but fusion is %r" % m["fusion"])

    # token list
    tokens = m["tokens"]
    tok_path = os.path.join(prompts_dir, prompt + ".tokens")
    if os.path.exists(tok_path):
        if tokens != read_tokens(tok_path):
            err("tokens differ from %s" % tok_path)
    else:
        err("no token file %s" % tok_path)
    n_tok = len(tokens)

    # logits
    lg = m["logits"]
    if lg["file"] != "logits.bin" or lg["dtype"] != "f32" or lg["vocab"] != VOCAB:
        err("unexpected logits descriptor %r" % lg)
    if lg["first_position"] + lg["positions"] != n_tok or lg["positions"] <= 0:
        err("logits cover [%d, %d), tokens %d" % (lg["first_position"], lg["first_position"] + lg["positions"], n_tok))
    lpath = os.path.join(d, "logits.bin")
    want = lg["positions"] * lg["vocab"] * 4
    if os.path.getsize(lpath) != want:
        err("logits.bin is %d bytes, expected %d" % (os.path.getsize(lpath), want))
    else:
        logits = np.fromfile(lpath, dtype=np.float32)
        if not np.isfinite(logits).all():
            err("logits.bin has %d non-finite values" % int((~np.isfinite(logits)).sum()))

    # tensors: offsets, sizes, ordering
    tensors = m["tensors"]
    tpath = os.path.join(d, "tensors.bin")
    fsize = os.path.getsize(tpath)
    end = 0
    prev_seq = -1
    prev_node = {}
    for i, e in enumerate(tensors):
        where = "tensor %d (%s)" % (i, e.get("name"))
        if e["seq"] <= prev_seq:
            err("%s: seq %d not increasing" % (where, e["seq"]))
        prev_seq = e["seq"]
        if e["seq"] != i:
            err("%s: seq %d is not its index" % (where, e["seq"]))
        if not 0 <= e["position"] < n_tok:
            err("%s: position %d out of range" % (where, e["position"]))
        key = e["position"]
        if key in prev_node and e["node"] <= prev_node[key]:
            err("%s: node %d not increasing within position %d" % (where, e["node"], key))
        prev_node[key] = e["node"]
        if len(e["shape"]) != 4 or any(n < 0 for n in e["shape"]):
            err("%s: bad shape %r" % (where, e["shape"]))
            continue
        if e["dtype"] not in ELEM:
            err("%s: dtype %s has no known element size" % (where, e["dtype"]))
            continue
        nel = e["shape"][0] * e["shape"][1] * e["shape"][2] * e["shape"][3]
        if e["bytes"] != nel * ELEM[e["dtype"]]:
            err("%s: %d bytes for shape %r %s" % (where, e["bytes"], e["shape"], e["dtype"]))
        if e["offset"] % ALIGN:
            err("%s: offset %d not %d-aligned" % (where, e["offset"], ALIGN))
        if e["offset"] < end:
            err("%s: offset %d overlaps the previous tensor (ends at %d)" % (where, e["offset"], end))
        if e["offset"] - end >= ALIGN:
            err("%s: gap of %d bytes before it" % (where, e["offset"] - end))
        end = e["offset"] + e["bytes"]
        if base_name(e) is None:
            err("%s: slot %d does not match the name" % (where, e["slot"]))
    if end != fsize:
        err("tensors.bin is %d bytes, entries end at %d" % (fsize, end))

    # per position: l_out slots in execution order
    by_pos = {}
    for e in tensors:
        by_pos.setdefault(e["position"], []).append(e)
    if taps in ("layers", "named", "all"):
        slots_seen = sorted({e["slot"] for e in tensors if e["slot"] >= 0})
        order = [s for s in SLOT_ORDER if s in set(slots_seen)]
        positions = sorted(by_pos)
        want_pos = list(range(n_tok)) if m["mode"] == "decode" else list(range(0, n_tok, 512))
        if positions != want_pos:
            err("tensors cover positions %r, expected %r" % (positions[:10], want_pos[:10]))
        for p in positions:
            got = [e["slot"] for e in by_pos[p] if base_name(e) == "l_out"]
            if got != order:
                err("position %d: l_out slots %r, expected %r" % (p, got, order))
        if len(slots_seen) < 48:
            notes.append("slot subset: %s" % ",".join(map(str, slots_seen)))

    names = {base_name(e) for e in tensors}
    if taps == "layers":
        extra = names - LAYER_NAMES
        if extra:
            err("layers dump has other names: %s" % sorted(extra))
        for p, es in sorted(by_pos.items()):
            missing = LAYER_NAMES - {base_name(e) for e in es}
            if missing:
                err("position %d: missing %s" % (p, sorted(missing)))
    if taps in ("named", "all"):
        absent = [" or ".join(alts) for alts in REQUIRED_NAMED if not any(a in names for a in alts)]
        if absent:
            err("named dump lacks %s" % ", ".join(absent))
        nan_names = set()
        data = np.memmap(tpath, dtype=np.uint8, mode="r") if fsize else None
        for e in tensors:
            if e["dtype"] == "f32" and e["bytes"]:
                v = np.frombuffer(data, dtype=np.float32, count=e["bytes"] // 4, offset=e["offset"])
                if np.isnan(v).any():
                    nan_names.add(e["name"])
        if nan_names:
            notes.append("NaN in %s" % sorted(nan_names)[:10])
    notes.append("%s %s taps=%s fusion=%s: %d tensors, %.1f MB, logits %d x %d" % (
        m["backend"], m["mode"], taps, m["fusion"], len(tensors), fsize / 1e6, lg["positions"], lg["vocab"]))
    return errors, notes


def find_dumps(paths):
    out = []
    for p in paths:
        if os.path.exists(os.path.join(p, "manifest.json")):
            out.append(p)
            continue
        for root, _dirs, files in os.walk(p):
            if "manifest.json" in files:
                out.append(root)
    return sorted(out)


def compare(dumps):
    by_prompt = {}
    for d in dumps:
        ref = os.path.basename(os.path.dirname(os.path.normpath(d)))
        by_prompt.setdefault(os.path.basename(os.path.normpath(d)), {})[ref] = d
    print("\nlogits against the cuda reference (max |diff|, top-1 agreement):")
    for prompt, refs in sorted(by_prompt.items()):
        if "cuda" not in refs:
            continue
        base = load_logits(refs["cuda"])
        for ref, d in sorted(refs.items()):
            if ref == "cuda":
                continue
            other = load_logits(d)
            first = max(base[0], other[0])
            a = base[1][first - base[0]:]
            b = other[1][first - other[0]:]
            n = min(len(a), len(b))
            a, b = a[:n], b[:n]
            same = bool(np.array_equal(a.view(np.uint32), b.view(np.uint32)))
            diff = float(np.abs(a.astype(np.float64) - b).max())
            top1 = float((a.argmax(1) == b.argmax(1)).mean())
            print("  %-6s %-13s positions %d-%d: %s, max |diff| %.4g, top-1 %.3f" % (
                prompt, ref, first, first + n - 1, "bit-identical" if same else "differs", diff, top1))


def load_logits(d):
    with open(os.path.join(d, "manifest.json")) as f:
        lg = json.load(f)["logits"]
    v = np.fromfile(os.path.join(d, "logits.bin"), dtype=np.float32).reshape(lg["positions"], lg["vocab"])
    return lg["first_position"], v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=[DEFAULT_ROOT])
    ap.add_argument("--prompts", default=os.path.join(REPO, "ref", "prompts"))
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()

    dumps = find_dumps(args.paths)
    if not dumps:
        print("no manifest.json under %s" % ", ".join(args.paths))
        return 1
    failed = 0
    for d in dumps:
        errors, notes = check_dump(d, args.prompts)
        status = "FAIL" if errors else "ok"
        print("%-4s %s" % (status, d))
        for n in notes:
            print("       %s" % n)
        for e in errors[:20]:
            print("     ! %s" % e)
        if len(errors) > 20:
            print("     ! ... %d more" % (len(errors) - 20))
        failed += bool(errors)
    print("%d dumps, %d failed" % (len(dumps), failed))
    if args.compare:
        compare(dumps)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
