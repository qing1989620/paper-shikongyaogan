"""Verify the 2026-12-02 experiment workspace after copying it to another host."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath


MANIFEST = "archive/snapshots/2026-12-02_migration/MIGRATION_INVENTORY.csv"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def filesystem_path(path: Path) -> Path:
    if os.name != "nt":
        return path
    value = str(path)
    if value.startswith("\\\\?\\"):
        return path
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)


def verify(root: Path, manifest: Path) -> tuple[int, int]:
    count = total = 0
    seen = set()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            relative = PurePosixPath(row["path"])
            path = (root / relative).resolve()
            if relative.is_absolute() or not path.is_relative_to(root) or relative in seen:
                raise ValueError(f"Invalid or repeated path: {relative}")
            seen.add(relative)
            path = filesystem_path(path)
            size = int(row["bytes"])
            if not path.is_file() or path.stat().st_size != size:
                raise ValueError(f"Missing file or size mismatch: {relative}")
            if digest(path) != row["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {relative}")
            count += 1
            total += size
            if count % 1000 == 0:
                print(f"Verified {count:,} files ({total / 2**30:.2f} GiB)", flush=True)
    if not count:
        raise ValueError("The migration manifest is empty")
    return count, total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = args.manifest or root / MANIFEST
    receipt = manifest.with_name("MIGRATION_COMPLETE.json")
    if args.manifest is None and receipt.exists():
        expected = json.loads(receipt.read_text(encoding="utf-8"))["inventory_sha256"]
        if digest(manifest) != expected:
            raise ValueError("The migration manifest differs from the snapshot receipt")
    count, total = verify(root, manifest)
    print(f"Verified {count:,} files, {total / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
