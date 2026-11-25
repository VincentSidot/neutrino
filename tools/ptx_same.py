#!/usr/bin/env python3
"""Whether a change leaves the kernels as they were: the PTX of the working
tree against the PTX of a commit.

    ptx_same.py COMMIT [zig build options, e.g. -Dmax-rows=4]

Builds the kernels' PTX twice with the same options (`zig build ptx`), in
the working tree and in a temporary worktree of COMMIT, and compares them
module by module. Two kinds of names change without the code changing: those
the compiler gives to anonymous constants (`__anon_605327`, renumbered by
any edit of the sources) and those of the functions it does not inline,
which spell the comptime parameters of the type they belong to (`Experts`
with one parameter more is another name). Both are replaced by their order
of appearance before comparing, so that what is compared is the code and
the data. The kernels' own names (`inkling_2_mini_v0_p3`) are left alone.

Prints one line per module and, for a module that differs, the first lines
that do. Exit status 0 when every module is the same. `zig-out/*.ptx` holds
the working tree's PTX afterwards. Run from the repository root.

Why a tool: `zig build` alone does not write `zig-out/*.ptx`, and a
comparison of hashes of those files after it compares a stale file with
itself (it did, 2026-11-25).
"""
import glob
import os
import re
import shutil
import subprocess
import sys

WORKTREE = os.path.join("zig-out", "bench", "ptx_same_worktree")
# An anonymous constant, or a mangled name (the separators of a Zig path).
ANON = re.compile(r"__anon_\d+|[\w$.]*_\$_[\w$.]*")


def build(cwd, options):
    for path in glob.glob(os.path.join(cwd, "zig-out", "kernels_*.ptx")):
        os.remove(path)
    result = subprocess.run(["zig", "build", "ptx"] + options, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"zig build ptx failed in {cwd}:\n{result.stderr[-2000:]}")
    modules = {}
    for path in sorted(glob.glob(os.path.join(cwd, "zig-out", "kernels_*.ptx"))):
        modules[os.path.basename(path)] = normalised(open(path).read())
    if not modules:
        sys.exit(f"zig build ptx wrote no PTX in {cwd}/zig-out")
    return modules


def normalised(text):
    """The PTX with its anonymous names numbered in their order of appearance."""
    order = {}

    def rename(match):
        return order.setdefault(match.group(0), f"__anon_{len(order)}")

    return ANON.sub(rename, text).splitlines()


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    commit, options = sys.argv[1], sys.argv[2:]
    if os.path.exists(WORKTREE):
        subprocess.run(["git", "worktree", "remove", "--force", WORKTREE], check=True)
    subprocess.run(["git", "worktree", "add", "--quiet", "--detach", WORKTREE, commit], check=True)
    try:
        theirs = build(WORKTREE, options)
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", WORKTREE], check=True)
        shutil.rmtree(WORKTREE, ignore_errors=True)
    ours = build(".", options)

    same = True
    for name in sorted(set(ours) | set(theirs)):
        if name not in ours or name not in theirs:
            print(f"DIFFERENT  {name}: only in {'the working tree' if name in ours else commit}")
            same = False
            continue
        a, b = theirs[name], ours[name]
        if a == b:
            print(f"same       {name}  ({len(a)} lines)")
            continue
        same = False
        differing = [i for i in range(min(len(a), len(b))) if a[i] != b[i]]
        print(f"DIFFERENT  {name}: {len(a)} lines at {commit}, {len(b)} in the working tree, {len(differing)} lines differ in the common part")
        for i in differing[:3]:
            print(f"    line {i + 1}\n      {commit}: {a[i].strip()[:110]}\n      working tree: {b[i].strip()[:110]}")
    print(f"the kernels are those of {commit}" if same else f"THE KERNELS ARE NOT THOSE OF {commit}")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
