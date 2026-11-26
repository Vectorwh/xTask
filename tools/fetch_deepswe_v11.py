#!/usr/bin/env python3
"""Fetch the Datacurve DeepSWE v1.1 task snapshot from GitHub.

Downloads datacurve-ai/deep-swe's ``tasks/`` directory into the shared
dataset layout ``<DEPENDENCE_PACKAGE_PATH>/datasets/deepswe_v11/tasks/``.
The snapshot holds one directory per task (task.toml, instruction.md,
tests/, solution/, environment/) — the single source the x86 runner reads
task metadata, agent prompts and verifier files from. Images stay on ECR
and are pulled on demand; this tool only syncs text.

Run on the control node (no NPU involved):

    python3 -m tools.fetch_deepswe_v11 [--dest /custom/root]
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

TARBALL_URL = "https://codeload.github.com/datacurve-ai/deep-swe/tar.gz/refs/heads/main"
EXPECTED_TASK_COUNT = 113


def default_dest() -> Path:
    from xtask.utils.resource_sync import get_dependence_package_path

    return Path(get_dependence_package_path()) / "datasets" / "deepswe_v11" / "tasks"


def real_tasks(tasks_root: Path) -> list[Path]:
    """Task dirs carrying an ext_id in task.toml (hello-world examples lack it)."""
    out = []
    for task_dir in sorted(p for p in tasks_root.iterdir() if p.is_dir()):
        toml = task_dir / "task.toml"
        if toml.is_file() and "ext_id" in toml.read_text(encoding="utf-8"):
            out.append(task_dir)
    return out


def fetch(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="deepswe_v11_") as tmp:
        tarball = Path(tmp) / "deep-swe.tar.gz"
        print(f"Downloading {TARBALL_URL}")
        with urllib.request.urlopen(TARBALL_URL, timeout=300) as resp, open(
            tarball, "wb"
        ) as out:
            shutil.copyfileobj(resp, out)
        staging = Path(tmp) / "staging"
        with tarfile.open(tarball, "r:gz") as tar:
            # tasks/README.md is a symlink to the repo root README; drop it.
            members = [m for m in tar.getmembers() if not m.issym() and not m.islnk()]
            tar.extractall(staging, members=members, filter="data")
        tasks_src = next(staging.glob("deep-swe-*/tasks"))
        count = len(real_tasks(tasks_src))
        if count != EXPECTED_TASK_COUNT:
            raise SystemExit(
                f"Unexpected DeepSWE task count: {count} (expected {EXPECTED_TASK_COUNT})"
            )
        if dest.exists():
            backup = dest.with_name(dest.name + ".old")
            if backup.exists():
                shutil.rmtree(backup)
            shutil.move(str(dest), str(backup))
            shutil.rmtree(str(backup), ignore_errors=True)
        shutil.move(str(tasks_src), str(dest))
    print(f"DeepSWE v1.1 snapshot ready: {dest} ({count} tasks)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Tasks directory (default: DEPENDENCE_PACKAGE_PATH/datasets/deepswe_v11/tasks)",
    )
    args = parser.parse_args()
    fetch(args.dest or default_dest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
