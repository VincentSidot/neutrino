#!/usr/bin/env python3
"""The header of a GGUF file: its metadata and its tensors.

    gguf_list.py FILE [--meta] [REGEX]

Prints one line per tensor whose name matches REGEX (all without it): name,
shape as the file gives it (innermost dimension first), element type, bytes
to the next tensor. `--meta` prints the metadata keys first, arrays cut to
their length and first values. Reads the header only, with the standard
library: no model is loaded and nothing of the file is trusted beyond its
own lengths. For looking at a file before a model description is written
for it.
"""
import re
import struct
import sys

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
         12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
         20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
         29: "IQ1_M", 30: "BF16", 39: "MXFP4", 40: "NVFP4"}
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Reader:
    def __init__(self, handle):
        self.handle = handle

    def take(self, fmt):
        size = struct.calcsize(fmt)
        data = self.handle.read(size)
        if len(data) != size:
            sys.exit("the file ends inside its header")
        return struct.unpack(fmt, data)[0]

    def string(self):
        length = self.take("<Q")
        if length > 1 << 24:
            sys.exit(f"a string of {length} bytes: not a GGUF header")
        return self.handle.read(length).decode("utf-8", errors="replace")

    def value(self, kind):
        if kind in SCALARS:
            return self.take(SCALARS[kind])
        if kind == 8:
            return self.string()
        if kind == 9:
            inner, count = self.take("<I"), self.take("<Q")
            head = [self.value(inner) for _ in range(min(count, 6))]
            for _ in range(count - len(head)):
                self.value(inner)
            return (count, head)
        sys.exit(f"metadata value of unknown kind {kind}")


def main():
    args = [a for a in sys.argv[1:] if a != "--meta"]
    if not args:
        sys.exit(__doc__)
    pattern = re.compile(args[1]) if len(args) > 1 else None
    with open(args[0], "rb") as handle:
        reader = Reader(handle)
        if handle.read(4) != b"GGUF":
            sys.exit("not a GGUF file")
        version, tensors, pairs = reader.take("<I"), reader.take("<Q"), reader.take("<Q")
        print(f"GGUF version {version}, {tensors} tensors, {pairs} metadata keys")
        for _ in range(pairs):
            key = reader.string()
            value = reader.value(reader.take("<I"))
            if "--meta" in sys.argv:
                if isinstance(value, tuple):
                    value = f"[{value[0]}] {value[1]}{' ...' if value[0] > len(value[1]) else ''}"
                print(f"  {key} = {str(value)[:110]}")
        infos = []
        for _ in range(tensors):
            name = reader.string()
            dims = [reader.take("<Q") for _ in range(reader.take("<I"))]
            kind, offset = reader.take("<I"), reader.take("<Q")
            infos.append((name, dims, kind, offset))
        handle.seek(0, 2)
        end = handle.tell()
    order = sorted(infos, key=lambda info: info[3])
    size = {info[0]: (order[i + 1][3] if i + 1 < len(order) else None) for i, info in enumerate(order)}
    total = 0
    for name, dims, kind, offset in infos:
        nxt = size[name]
        span = (nxt - offset) if nxt is not None else None
        if span is not None:
            total += span
        if pattern is None or pattern.search(name):
            shape = " x ".join(str(d) for d in dims)
            print(f"  {name:<44} {shape:<22} {TYPES.get(kind, f'type {kind}'):<8} {'' if span is None else f'{span:>12}'}")
    print(f"{len(infos)} tensors, {total / 1e6:.1f} MB of data before the last one; file {end / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
