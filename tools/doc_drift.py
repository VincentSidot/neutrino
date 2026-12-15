#!/usr/bin/env python3
"""Lightweight documentation drift checker for neutrino.

Checks that `docs/STATE.md` and `AGENTS.md` stay aligned with the repo:
1. `docs/STATE.md` has a valid `Last update: YYYY-MM-DD` date.
2. Every `profiles/*.zon` stem is documented in `docs/STATE.md` and `AGENTS.md`.
3. Every closed ticket in `.tickets/closed/` whose latest `-> CLOSED` log date
   is newer than `docs/STATE.md`'s `Last update:` date is flagged.
4. `--staged` mode (used as a non-blocking advisory in `.githooks/pre-commit`):
   warns when staged changes close a ticket, add a profile, or add a new
   top-level subsystem under `src/` without updating `docs/STATE.md` or
   `AGENTS.md`.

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
PROFILES_DIR = "profiles"
CLOSED_TICKETS_DIR = os.path.join(".tickets", "closed")

LAST_UPDATE_RE = re.compile(r"Last update:\s*(\d{4}-\d{2}-\d{2})")
CLOSED_LOG_RE = re.compile(r"^-\s*(\d{4}-\d{2}-\d{2})\s+.*->\s*CLOSED\b", re.MULTILINE)
FRONTMATTER_TITLE_RE = re.compile(r"^title:\s*(.+)$", re.MULTILINE)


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


def check_profiles(root: str, state_text: str, agents_text: str) -> list[str]:
    warns: list[str] = []
    pdir = os.path.join(root, PROFILES_DIR)
    if not os.path.isdir(pdir):
        return warns
    for name in sorted(os.listdir(pdir)):
        if not name.endswith(".zon"):
            continue
        stem = name[:-4]
        if stem not in state_text:
            warns.append(f"profile '{stem}' ({PROFILES_DIR}/{name}) is not mentioned in {STATE_PATH}")
        if stem not in agents_text:
            warns.append(f"profile '{stem}' ({PROFILES_DIR}/{name}) is not mentioned in {AGENTS_PATH}")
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
                # Only warn if this top-level src/<sub >/ didn't exist in HEAD.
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

    if closed_tickets and not state_touched:
        warns.append(
            f"staged commit closes ticket(s) {', '.join(closed_tickets)} without updating {STATE_PATH}"
        )
    if added_profiles and (not state_touched or not agents_touched):
        warns.append(
            f"staged commit adds profile(s) {', '.join(added_profiles)} without updating {STATE_PATH}/{AGENTS_PATH}"
        )
    if added_src_dirs and (not state_touched or not agents_touched):
        warns.append(
            f"staged commit introduces new subsystem(s) {', '.join(sorted(added_src_dirs))} "
            f"without updating {STATE_PATH}/{AGENTS_PATH}"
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

    state_text = read_text(os.path.join(root, STATE_PATH))
    agents_text = read_text(os.path.join(root, AGENTS_PATH))
    state_date = parse_state_date(state_text)

    warns: list[str] = []
    warns.extend(check_profiles(root, state_text, agents_text))
    warns.extend(check_closed_tickets(root, state_date))

    if warns:
        for w in warns:
            print(f"doc-drift: {w}")
        return 1 if args.strict else 0

    date_str = state_date.isoformat() if state_date else "unknown"
    print(f"doc-drift: OK ({STATE_PATH} Last update: {date_str}, all profiles & closed tickets in sync)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
