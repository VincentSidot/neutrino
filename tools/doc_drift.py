#!/usr/bin/env python3
"""Lightweight documentation drift checker for neutrino.

Checks that `docs/STATE.md`, `AGENTS.md`, `configs/serve.example.zon`, and the
onboarding docs (`docs/ai-onboarding.md`, `docs/onboarding/*.md`) stay aligned
with the codebase:
1. `docs/STATE.md` has a valid `Last update: YYYY-MM-DD` date.
2. Every `profiles/*.zon` stem is documented in `docs/STATE.md`, `AGENTS.md`,
   `docs/ai-onboarding.md`, and `docs/onboarding/03-custom-builds.md`.
3. Every closed ticket in `.tickets/closed/` whose latest `-> CLOSED` log date
   is newer than `docs/STATE.md`'s `Last update:` date is flagged.
4. Zig version in `build.zig.zon` (`minimum_zig_version`) matches `README.md`,
   `AGENTS.md`, `docs/ai-onboarding.md`, and `docs/onboarding/01-setup-from-scratch.md`.
5. Every user-facing `-D` build option in `build.zig` and `build/harnesses.zig`
   is documented in `docs/onboarding/03-custom-builds.md`.
6. Every field of `FileConfig` in `src/serve/config.zig` appears in
   `configs/serve.example.zon`.
7. Every top-level `src/<dir>/` subsystem is documented in
   `docs/onboarding/05-development.md`.
8. Zero broken local Markdown links across `README.md`, `AGENTS.md`,
   `docs/ai-onboarding.md`, and `docs/onboarding/*.md`.
9. `--staged` mode (used as a non-blocking advisory in `.githooks/pre-commit`):
   warns when staged changes close a ticket, add a profile, add a new
   top-level `src/<dir>/` subsystem, or change build options / `FileConfig`
   without updating the corresponding docs.

Exit code:
- Default (advisory) and `--staged`: always 0 (prints concise warnings).
- `--strict`: exits 1 if any drift is detected.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from datetime import date
from typing import Optional

STATE_PATH = "docs/STATE.md"
AGENTS_PATH = "AGENTS.md"
README_PATH = "README.md"
AI_ONBOARDING_PATH = "docs/ai-onboarding.md"
ONBOARDING_DIR = "docs/onboarding"
ONBOARDING_SETUP_PATH = "docs/onboarding/01-setup-from-scratch.md"
ONBOARDING_BUILDS_PATH = "docs/onboarding/03-custom-builds.md"
ONBOARDING_DEV_PATH = "docs/onboarding/05-development.md"
SERVE_CONFIG_SRC = "src/serve/config.zig"
SERVE_CONFIG_EXAMPLE = "configs/serve.example.zon"
PROFILES_DIR = "profiles"
CLOSED_TICKETS_DIR = os.path.join(".tickets", "closed")

INTERNAL_BUILD_OPTS = {
    "kernel-lines",
    "model",
    "ref",
    "mtp-prompt",
    "mtp-prefill",
    "mtp-gen",
    "mtp-ple",
}

LAST_UPDATE_RE = re.compile(r"Last update:\s*(\d{4}-\d{2}-\d{2})")
CLOSED_LOG_RE = re.compile(r"^-\s*(\d{4}-\d{2}-\d{2})\s+.*->\s*CLOSED\b", re.MULTILINE)
FRONTMATTER_TITLE_RE = re.compile(r"^title:\s*(.+)$", re.MULTILINE)
BUILD_OPT_RE = re.compile(r'b\.option\([^,]+,\s*"([a-z0-9-]+)"')
FILE_CONFIG_BLOCK_RE = re.compile(r"pub const FileConfig = struct \{(.*?)\n\};", re.DOTALL)
FIELD_NAME_RE = re.compile(r"^\s*([a-z][a-z0-9_]*)\s*:", re.MULTILINE)
MIN_ZIG_VER_RE = re.compile(r'\.minimum_zig_version\s*=\s*"([^"]+)"')
MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def repo_root() -> str:
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def parse_state_date(state_text: str) -> Optional[date]:
    m = LAST_UPDATE_RE.search(state_text)
    if not m:
        return None
    try:
        return date.fromisoformat(m.group(1))
    except ValueError:
        return None


def check_profiles(root: str, docs: dict[str, str]) -> list[str]:
    warns: list[str] = []
    pdir = os.path.join(root, PROFILES_DIR)
    if not os.path.isdir(pdir):
        return warns
    required_docs = (STATE_PATH, AGENTS_PATH, AI_ONBOARDING_PATH, ONBOARDING_BUILDS_PATH)
    for name in sorted(os.listdir(pdir)):
        if not name.endswith(".zon"):
            continue
        stem = name[:-4]
        for doc_rel in required_docs:
            text = docs.get(doc_rel, "")
            if stem not in text:
                warns.append(f"profile '{stem}' ({PROFILES_DIR}/{name}) is not mentioned in {doc_rel}")
    return warns


def check_closed_tickets(root: str, state_date: Optional[date]) -> list[str]:
    if state_date is None:
        return [f"{STATE_PATH} is missing a valid 'Last update: YYYY-MM-DD' date"]
    warns: list[str] = []
    cdir = os.path.join(root, CLOSED_TICKETS_DIR)
    if not os.path.isdir(cdir):
        return warns
    stale: list[tuple[int, str, str]] = []
    for name in sorted(os.listdir(cdir), key=lambda x: int(x) if x.isdigit() else 0):
        if not name.isdigit():
            continue
        md = os.path.join(cdir, name, "ticket.md")
        if not os.path.isfile(md):
            continue
        text = read_text(md)
        dates = CLOSED_LOG_RE.findall(text)
        if not dates:
            continue
        try:
            closed_date = date.fromisoformat(dates[-1])
        except ValueError:
            continue
        if closed_date > state_date:
            tm = FRONTMATTER_TITLE_RE.search(text)
            title = tm.group(1).strip() if tm else ""
            stale.append((int(name), dates[-1], title))
    if stale:
        ids = ", ".join(f"#{tid} ({d})" for tid, d, _ in stale)
        warns.append(
            f"{STATE_PATH} (Last update: {state_date.isoformat()}) predates "
            f"{len(stale)} closed ticket(s): {ids}"
        )
    return warns


def check_zig_version(root: str, docs: dict[str, str]) -> list[str]:
    zon_path = os.path.join(root, "build.zig.zon")
    if not os.path.isfile(zon_path):
        return []
    m = MIN_ZIG_VER_RE.search(read_text(zon_path))
    if not m:
        return []
    zig_ver = m.group(1).strip()
    warns: list[str] = []
    for doc_rel in (README_PATH, AGENTS_PATH, AI_ONBOARDING_PATH, ONBOARDING_SETUP_PATH):
        if zig_ver not in docs.get(doc_rel, ""):
            warns.append(f"Zig version '{zig_ver}' from build.zig.zon is not mentioned in {doc_rel}")
    return warns


def check_build_options(root: str, builds_doc: str) -> list[str]:
    warns: list[str] = []
    opts: set[str] = set()
    for rel in ("build.zig", "build/harnesses.zig"):
        full = os.path.join(root, rel)
        if os.path.isfile(full):
            opts.update(BUILD_OPT_RE.findall(read_text(full)))
    for opt in sorted(opts - INTERNAL_BUILD_OPTS):
        if f"-D{opt}" not in builds_doc:
            warns.append(f"build option '-D{opt}' is not documented in {ONBOARDING_BUILDS_PATH}")
    return warns


def check_serve_config_example(root: str) -> list[str]:
    src_path = os.path.join(root, SERVE_CONFIG_SRC)
    example_path = os.path.join(root, SERVE_CONFIG_EXAMPLE)
    if not (os.path.isfile(src_path) and os.path.isfile(example_path)):
        return []
    m = FILE_CONFIG_BLOCK_RE.search(read_text(src_path))
    if not m:
        return [f"could not locate FileConfig struct in {SERVE_CONFIG_SRC}"]
    example_text = read_text(example_path)
    warns: list[str] = []
    for field in FIELD_NAME_RE.findall(m.group(1)):
        if f".{field}" not in example_text:
            warns.append(
                f"FileConfig field '.{field}' ({SERVE_CONFIG_SRC}) is missing from {SERVE_CONFIG_EXAMPLE}"
            )
    return warns


def check_src_subsystems(root: str, dev_doc: str) -> list[str]:
    src_dir = os.path.join(root, "src")
    if not os.path.isdir(src_dir):
        return []
    warns: list[str] = []
    for entry in sorted(os.listdir(src_dir)):
        if entry.startswith("."):
            continue
        if os.path.isdir(os.path.join(src_dir, entry)):
            if f"{entry}/" not in dev_doc:
                warns.append(f"subsystem 'src/{entry}/' is not documented in {ONBOARDING_DEV_PATH}")
    return warns


def check_markdown_links(root: str) -> list[str]:
    doc_files = [README_PATH, AGENTS_PATH, AI_ONBOARDING_PATH, "docs/models/README.md"]
    for subdir in (ONBOARDING_DIR, "docs/tooling"):
        sdir = os.path.join(root, subdir)
        if os.path.isdir(sdir):
            for name in sorted(os.listdir(sdir)):
                if name.endswith(".md"):
                    doc_files.append(f"{subdir}/{name}")
    warns: list[str] = []
    for rel in doc_files:
        full_doc = os.path.join(root, rel)
        if not os.path.isfile(full_doc):
            continue
        base_dir = os.path.dirname(full_doc)
        text = read_text(full_doc)
        for m in MD_LINK_RE.finditer(text):
            target = m.group(1).strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_path = target.split("#", 1)[0]
            if not target_path:
                continue
            resolved = os.path.normpath(os.path.join(base_dir, target_path))
            if resolved != root and not resolved.startswith(root + os.sep):
                warns.append(f"link escapes repository root in {rel}: ({target})")
            elif not os.path.exists(resolved):
                warns.append(f"broken link in {rel}: ({target})")
    return warns


def check_staged(root: str) -> list[str]:
    out = subprocess.run(
        ["git", "-C", root, "diff", "--cached", "--name-status"],
        capture_output=True,
        text=True,
        check=True,
    )
    staged_paths: set[str] = set()
    closed_tickets: list[str] = []
    added_profiles: list[str] = []
    added_src_dirs: set[str] = set()

    for line in out.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        status = parts[0]
        path = parts[-1]
        staged_paths.add(path)

        if path.startswith(".tickets/closed/") and path.endswith("/ticket.md"):
            tid = path.split("/")[2]
            if status.startswith(("A", "R")):
                closed_tickets.append(f"#{tid}")
        elif path.startswith("profiles/") and path.endswith(".zon") and status.startswith("A"):
            added_profiles.append(path)
        elif path.startswith("src/") and status.startswith("A"):
            segs = path.split("/")
            if len(segs) >= 3:
                sub = segs[1]
                # Only warn if this top-level src/<sub>/ didn't exist in HEAD.
                exists = subprocess.run(
                    ["git", "-C", root, "ls-tree", "-d", "--name-only", "HEAD", f"src/{sub}"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if exists.returncode == 0 and not exists.stdout.strip():
                    added_src_dirs.add(f"src/{sub}/")

    warns: list[str] = []
    state_touched = STATE_PATH in staged_paths
    agents_touched = AGENTS_PATH in staged_paths
    onboarding_touched = any(
        p == AI_ONBOARDING_PATH or p.startswith(f"{ONBOARDING_DIR}/") for p in staged_paths
    )

    if closed_tickets and not state_touched:
        warns.append(
            f"staged commit closes ticket(s) {', '.join(closed_tickets)} without updating {STATE_PATH}"
        )
    if added_profiles and (not state_touched or not agents_touched or not onboarding_touched):
        warns.append(
            f"staged commit adds profile(s) {', '.join(added_profiles)} without updating "
            f"{STATE_PATH}/{AGENTS_PATH}/onboarding docs"
        )
    if added_src_dirs and (not state_touched or not agents_touched or not onboarding_touched):
        warns.append(
            f"staged commit introduces new subsystem(s) {', '.join(sorted(added_src_dirs))} "
            f"without updating {STATE_PATH}/{AGENTS_PATH}/{ONBOARDING_DEV_PATH}"
        )
    if SERVE_CONFIG_SRC in staged_paths and SERVE_CONFIG_EXAMPLE not in staged_paths:
        warns.append(
            f"staged commit edits {SERVE_CONFIG_SRC}; check if {SERVE_CONFIG_EXAMPLE} needs an update"
        )
    if ("build.zig" in staged_paths or "build/harnesses.zig" in staged_paths) and (
        ONBOARDING_BUILDS_PATH not in staged_paths
    ):
        diff = subprocess.run(
            ["git", "-C", root, "diff", "--cached", "--", "build.zig", "build/harnesses.zig"],
            capture_output=True,
            text=True,
            check=False,
        )
        if "b.option(" in diff.stdout:
            warns.append(
                f"staged commit changes build options; check if {ONBOARDING_BUILDS_PATH} needs an update"
            )
    return warns


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Check neutrino docs for drift.")
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Check staged git changes only (advisory pre-commit mode)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any drift warning is found",
    )
    args = parser.parse_args(argv)
    root = repo_root()

    if args.staged:
        warns = check_staged(root)
        for w in warns:
            print(f"doc-drift (advisory): {w}")
        return 1 if (args.strict and warns) else 0

    docs: dict[str, str] = {}
    for rel in (
        STATE_PATH,
        AGENTS_PATH,
        README_PATH,
        AI_ONBOARDING_PATH,
        ONBOARDING_SETUP_PATH,
        ONBOARDING_BUILDS_PATH,
        ONBOARDING_DEV_PATH,
    ):
        full = os.path.join(root, rel)
        docs[rel] = read_text(full) if os.path.isfile(full) else ""

    state_date = parse_state_date(docs[STATE_PATH])

    warns: list[str] = []
    warns.extend(check_profiles(root, docs))
    warns.extend(check_closed_tickets(root, state_date))
    warns.extend(check_zig_version(root, docs))
    warns.extend(check_build_options(root, docs[ONBOARDING_BUILDS_PATH]))
    warns.extend(check_serve_config_example(root))
    warns.extend(check_src_subsystems(root, docs[ONBOARDING_DEV_PATH]))
    warns.extend(check_markdown_links(root))

    if warns:
        for w in warns:
            print(f"doc-drift: {w}")
        return 1 if args.strict else 0

    date_str = state_date.isoformat() if state_date else "unknown"
    print(
        f"doc-drift: OK ({STATE_PATH} Last update: {date_str}, profiles, build options, "
        f"config, subsystems & links in sync)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
