"""Per-gender (demographic) evaluation of a checkpoint on a pairs file.

VGGFace2 only labels gender, so this is the one demographic split the data
supports. Same-gender negatives are used for each group's FAR; cross-gender
negatives are reported separately because they are easier matches.

Usage:
    python Scripts/eval_demographics.py --pairs Data/pairs_test_big.txt
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, pick_device  # noqa: E402
from eval_pairs import _auc, _resolve, embed_paths, read_pairs  # noqa: E402

META = ROOT / "Data" / "VGG-Face2" / "meta" / "identity_meta.csv"


def load_gender(path=META):
    gender = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row = {}
            for k, v in raw.items():
                if isinstance(v, list):
                    v = " ".join(v)
                row[(k or "").strip().lstrip("\ufeff")] = (v or "").strip()
            gid = row.get("Class_ID", "")
            g = row.get("Gender", "").lower()
            if gid and g in ("m", "f"):
                gender[gid] = g
    return gender


def identity_of(path):
    return Path(path).parent.name


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((centre - margin) / denom, (centre + margin) / denom)


def main():
    ap = argparse.ArgumentParser(description="Gender breakdown of pair metrics")
    ap.add_argument("--config", default=None)
    ap.add_argument("--ckpt", default="runs/best.pt")
    ap.add_argument("--pairs", default="Data/pairs_test_big.txt")
    ap.add_argument("--threshold", type=float, default=None,
                    help="decision threshold (default: config eval.threshold)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device)
    threshold = args.threshold if args.threshold is not None else cfg["eval"].get("threshold")
    if threshold is None:
        raise SystemExit("no threshold: run eval_pairs.py --write-threshold first")

    from eval_pairs import load_model_from_ckpt
    model, ckpt = load_model_from_ckpt(ROOT / args.ckpt if not Path(args.ckpt).is_absolute() else args.ckpt, device)

    pairs = read_pairs(ROOT / args.pairs if not Path(args.pairs).is_absolute() else args.pairs)
    pairs = [(_resolve(a, cfg), _resolve(b, cfg), label) for a, b, label in pairs]

    gender = load_gender()
    paths, seen = [], set()
    for a, b, _ in pairs:
        for p in (a, b):
            if p not in seen:
                seen.add(p)
                paths.append(p)

    embeddings = embed_paths(model, paths, cfg, device, batch_size=64, workers=0)
    index = {p: i for i, p in enumerate(paths)}
    sims = np.array([float(np.dot(embeddings[index[a]], embeddings[index[b]])) for a, b, _ in pairs])
    labels = np.array([l for _, _, l in pairs])
    ga = np.array([gender.get(identity_of(a), "?") for a, _, _ in pairs])
    gb = np.array([gender.get(identity_of(b), "?") for _, b, _ in pairs])

    groups = []
    for g in ("m", "f"):
        pos = (labels == 1) & (ga == g) & (gb == g)
        neg = (labels == 0) & (ga == g) & (gb == g)
        groups.append((g, pos, neg))
    xpos = (labels == 1) & (ga != gb)
    xneg = (labels == 0) & (ga != gb)

    def metrics(mask_pos, mask_neg):
        p, n = sims[mask_pos], sims[mask_neg]
        if len(n) == 0:
            return None
        far = n >= threshold
        f1, f2 = wilson(int(far.sum()), len(far))
        out = {
            "positives": int(len(p)),
            "negatives": int(len(n)),
            "far": float(far.mean()),
            "far_ci": [float(f1), float(f2)],
            "mean_neg": float(n.mean()),
        }
        if len(p) == 0:
            out.update(auc=None, tar=None, frr=None, tar_ci=None, mean_pos=None)
            return out
        tar = p >= threshold
        t1, t2 = wilson(int(tar.sum()), len(tar))
        out.update({
            "auc": _auc(p, n),
            "tar": float(tar.mean()),
            "tar_ci": [float(t1), float(t2)],
            "frr": float(1 - tar.mean()),
            "mean_pos": float(p.mean()),
        })
        return out

    out = {"threshold": threshold, "checkpoint": args.ckpt,
           "pairs": str(args.pairs), "groups": {}}
    print(f"threshold {threshold:.4f}  |  pairs {args.pairs}\n")
    print(f"{'group':14s} {'pos':>6s} {'neg':>6s} {'AUC':>6s} {'FAR':>7s} {'TAR':>7s} {'FRR':>7s}")
    all_pos = labels == 1
    all_neg = labels == 0
    rows = [("male", *groups[0][1:]), ("female", *groups[1][1:]),
            ("cross-gender neg", xpos, xneg), ("overall", all_pos, all_neg)]
    for name, pos, neg in rows:
        m = metrics(pos, neg)
        if m is None:
            print(f"{name:14s} (no pairs)")
            continue
        out["groups"][name] = m
        auc = f"{m['auc']:6.3f}" if m["auc"] is not None else "     -"
        tar = f"{m['tar']:7.3%}" if m["tar"] is not None else "      -"
        frr = f"{m['frr']:7.3%}" if m["frr"] is not None else "      -"
        print(f"{name:14s} {m['positives']:6d} {m['negatives']:6d} {auc} "
              f"{m['far']:7.3%} {tar} {frr}")

    if "male" in out["groups"] and "female" in out["groups"]:
        dm = out["groups"]["male"]
        df = out["groups"]["female"]
        print(f"\ndelta TAR (male - female): {dm['tar'] - df['tar']:+.3f}  "
              f"(male 95% CI {dm['tar_ci'][0]:.3f}-{dm['tar_ci'][1]:.3f}, "
              f"female {df['tar_ci'][0]:.3f}-{df['tar_ci'][1]:.3f})")
        out["delta_tar_male_minus_female"] = dm["tar"] - df["tar"]

    runs = cfg["paths"]["runs"]
    runs.mkdir(parents=True, exist_ok=True)
    dst = runs / "eval_demographics.json"
    dst.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n-> {dst}")


if __name__ == "__main__":
    main()
