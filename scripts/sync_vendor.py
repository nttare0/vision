#!/usr/bin/env python3
"""Sync the vendored Vision Core copies into the HA component.

HACS installs only ``custom_components/llmvision``, and vision-contracts
/ vision-core are not on PyPI — so the integration ships a byte-for-byte
copy of both packages under ``custom_components/llmvision/vendor/``.
The copy must never drift from the real packages: CI's HACS artifact job
and ``tests/test_vision_hacs.py`` run this script in ``--check`` mode
and fail when it is stale.

Usage:
  python scripts/sync_vendor.py           # regenerate vendor/
  python scripts/sync_vendor.py --check   # exit 1 if vendor/ is stale
"""

from __future__ import annotations

import argparse
import filecmp
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SOURCES = {
    "vision_contracts": REPO / "packages" / "vision-contracts" / "src" / "vision_contracts",
    "vision_core": REPO / "packages" / "vision-core" / "src" / "vision_core",
}
VENDOR = REPO / "custom_components" / "llmvision" / "vendor"
EXCLUDED_DIRS = {"__pycache__"}


def _files(root: Path) -> dict[str, Path]:
    """All shipped files under root, keyed by relative path."""
    out: dict[str, Path] = {}
    if not root.is_dir():
        return out
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if set(rel.parts) & EXCLUDED_DIRS or path.suffix == ".pyc":
            continue
        if path.is_file():
            out[str(rel)] = path
    return out


def sync(check: bool) -> int:
    stale: list[str] = []
    for name, src in SOURCES.items():
        dst = VENDOR / name
        src_files = _files(src)
        dst_files = _files(dst)
        for rel, src_path in src_files.items():
            dst_path = dst_files.get(rel)
            if dst_path is None or not filecmp.cmp(src_path, dst_path, shallow=False):
                stale.append(f"{name}/{rel}")
        for rel in sorted(set(dst_files) - set(src_files)):
            stale.append(f"{name}/{rel} (extra in vendor)")

        if not check:
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(
                src, dst, ignore=shutil.ignore_patterns(*EXCLUDED_DIRS, "*.pyc")
            )

    if check:
        if stale:
            print("vendor tree is stale — run: python scripts/sync_vendor.py")
            for item in stale:
                print(f"  - {item}")
            return 1
        print("vendor tree matches package sources")
        return 0
    print(f"vendor synced -> {VENDOR}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="verify only; exit 1 when stale"
    )
    args = parser.parse_args(argv)
    return sync(check=args.check)


if __name__ == "__main__":
    sys.exit(main())
