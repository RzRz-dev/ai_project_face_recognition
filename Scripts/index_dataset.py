"""Scan Data/aligned/<split> once and write a compact index CSV per split.

Produces:
    Data/index/<split>.csv         label,path      (path relative to Data/aligned)
    Data/index/<split>_labels.json identity -> label

Training/eval then read the CSV instead of enumerating millions of files, so
epoch startup stays fast and RAM use stays flat.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402


def index_split(split_dir, out_dir, split, exts=(".jpg", ".jpeg", ".png")):
    identities = sorted(d for d in split_dir.iterdir() if d.is_dir() and not d.name.startswith("_"))
    if not identities:
        print(f"[{split}] no identity folders in {split_dir}")
        return 0, 0

    labels = {}
    total = 0
    t0 = time.time()
    out_csv = out_dir / f"{split}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "path"])
        for label, identity in enumerate(identities):
            files = sorted(p for p in identity.iterdir() if p.suffix.lower() in exts)
            if not files:
                continue
            labels[identity.name] = label
            for p in files:
                w.writerow([label, f"{split}/{identity.name}/{p.name}"])
            total += len(files)

    (out_dir / f"{split}_labels.json").write_text(
        json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    print(f"[{split}] {len(labels)} identities, {total} images -> {out_csv} "
          f"({time.time() - t0:.1f}s)")
    return len(labels), total


def main():
    ap = argparse.ArgumentParser(description="Build index CSVs from aligned crops")
    ap.add_argument("--aligned", default="Data/aligned", help="folder with train/ val/ test/")
    ap.add_argument("--out", default="Data/index")
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    args = ap.parse_args()

    aligned = Path(args.aligned)
    if not aligned.is_absolute():
        aligned = ROOT / aligned
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not aligned.exists():
        raise SystemExit(f"missing {aligned}; run preprocess_vggface2.py first")

    for split in args.splits:
        d = aligned / split
        if d.exists():
            index_split(d, out_dir, split)
        else:
            print(f"[{split}] skipped (no folder)")


if __name__ == "__main__":
    main()
