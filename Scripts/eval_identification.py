"""Rank-1 closed-set identification on aligned test crops.

Gallery: mean embedding of the first N photos of each identity.
Probe:   one later photo of the same identity.

Reports rank-1 / rank-5 accuracy and how many probes would be rejected
below the configured threshold (i.e. treated as "unknown").

Usage:
    python Scripts/eval_identification.py --ids 200 --enroll 4
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, pick_device  # noqa: E402
from eval_pairs import embed_paths, load_model_from_ckpt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Closed-set 1:N rank-1 accuracy")
    ap.add_argument("--config", default=None)
    ap.add_argument("--ckpt", default="runs/best.pt")
    ap.add_argument("--index", default="Data/index/test.csv")
    ap.add_argument("--aligned", default=None,
                    help="folder holding the crops referenced by --index (default: config)")
    ap.add_argument("--ids", type=int, default=200, help="number of identities to use")
    ap.add_argument("--enroll", type=int, default=4, help="photos averaged per identity")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device)
    threshold = args.threshold if args.threshold is not None else cfg["eval"].get("threshold")
    if args.aligned:
        cfg["paths"]["aligned"] = Path(args.aligned)

    ckpt = Path(args.ckpt)
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt
    model, _ = load_model_from_ckpt(ckpt, device)

    index_csv = Path(args.index)
    if not index_csv.is_absolute():
        index_csv = ROOT / index_csv

    by_id = defaultdict(list)
    import csv as _csv
    with open(index_csv, newline="", encoding="utf-8") as f:
        reader = _csv.reader(f)
        next(reader, None)
        for _, rel in reader:
            by_id[Path(rel).parent.name].append(rel)

    usable = [i for i, files in sorted(by_id.items()) if len(files) >= args.enroll + 1]
    usable = usable[: args.ids]
    if not usable:
        raise SystemExit("no identity has enough images")

    gallery_paths, probe_paths, names = [], [], []
    for ident in usable:
        files = sorted(by_id[ident])
        gallery_paths.extend(files[: args.enroll])
        probe_paths.append(files[args.enroll])
        names.append(ident)

    emb = embed_paths(model, gallery_paths + probe_paths, cfg, device, batch_size=64, workers=0)
    e_gallery = emb[: len(gallery_paths)]
    e_probe = emb[len(gallery_paths):]

    centroids = []
    for k in range(len(names)):
        chunk = e_gallery[k * args.enroll:(k + 1) * args.enroll]
        c = chunk.mean(0)
        c /= max(1e-12, np.linalg.norm(c))
        centroids.append(c)
    centroids = np.stack(centroids)

    sims = e_probe @ centroids.T                 # [P, G]
    order = np.argsort(-sims, axis=1)
    rank1 = order[:, 0]
    top1_sim = sims[np.arange(len(names)), rank1]

    correct = rank1 == np.arange(len(names))
    r1 = float(correct.mean())
    top5 = float(np.mean([np.arange(len(names))[k] in order[k, :5] for k in range(len(names))]))
    mean_correct_sim = float(top1_sim[correct].mean()) if correct.any() else float("nan")
    accepted = top1_sim >= threshold if threshold is not None else np.ones(len(names), bool)

    print(f"identities        : {len(names)}  (gallery {args.enroll} photos each)")
    print(f"rank-1 accuracy   : {r1:.4f}  ({int(correct.sum())}/{len(names)})")
    print(f"rank-5 accuracy   : {top5:.4f}")
    print(f"mean top-1 sim    : {float(top1_sim.mean()):.3f}  (correct: {mean_correct_sim:.3f})")
    if threshold is not None:
        print(f"threshold         : {threshold:.4f}")
        print(f"accepted above thr: {float(accepted.mean()):.3%} of probes")
        print(f"rank-1 AND accept : {float((correct & accepted).mean()):.3%}")

    out = {
        "identities": len(names), "enroll": args.enroll, "threshold": threshold,
        "rank1": r1, "rank5": top5,
        "mean_top1_similarity": float(top1_sim.mean()),
        "accepted_rate": float(accepted.mean()) if threshold is not None else None,
        "rank1_and_accepted": float((correct & accepted).mean()) if threshold is not None else None,
        "checkpoint": str(ckpt),
    }
    runs = cfg["paths"]["runs"]
    runs.mkdir(parents=True, exist_ok=True)
    dst = runs / "eval_identification.json"
    dst.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
