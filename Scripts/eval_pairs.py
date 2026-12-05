"""Score a trained encoder on a pairs file and report ROC / FAR / FRR / TAR.

Pairs file format (one per line):
    path_a path_b label        label 1 = same person, 0 = different

Paths may be absolute or relative to Data/aligned.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, pick_device, save_config  # noqa: E402
from model import build_model  # noqa: E402


# --------------------------------------------------------------------------- data
class _ImageList(Dataset):
    def __init__(self, paths, root, size, mean, std):
        self.paths = paths
        self.root = Path(root)
        self.size = size
        self.mean = mean
        self.std = std

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = Path(self.paths[i])
        if not p.is_absolute():
            p = self.root / p
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(str(p))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        img = (img - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(np.transpose(img, (2, 0, 1))))


def read_pairs(path):
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 3:
                continue
            pairs.append((parts[0], parts[1], int(parts[2])))
    if not pairs:
        raise SystemExit(f"no pairs in {path}")
    return pairs


def _resolve(raw, cfg):
    """Pair paths may be absolute, project-relative (Data/aligned/...) or
    aligned-relative (val/n001234/0001.jpg). Accept all three."""
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    for base in (ROOT, Path(cfg["paths"]["aligned"])):
        candidate = base / p
        if candidate.exists():
            return str(candidate)
    return str(ROOT / p)


@torch.no_grad()
def embed_paths(model, paths, cfg, device="cuda", batch_size=64, workers=0):
    ds = _ImageList(paths, cfg["paths"]["aligned"], cfg["data"]["size"],
                    cfg["data"]["mean"], cfg["data"]["std"])
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=(device == "cuda"))
    out = []
    model.eval()
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            emb = model(batch)
        out.append(F.normalize(emb.float(), dim=1).cpu())
    return torch.cat(out, 0).numpy()


def pair_scores(embeddings, paths, pairs):
    """Cosine similarity per pair, split into positives and negatives."""
    index = {p: i for i, p in enumerate(paths)}
    pos, neg = [], []
    for a, b, label in pairs:
        ia, ib = index.get(a), index.get(b)
        if ia is None or ib is None:
            continue
        s = float(np.dot(embeddings[ia], embeddings[ib]))
        (pos if label == 1 else neg).append(s)
    if not pos or not neg:
        raise SystemExit("pair file must contain both labels 1 and 0")
    return np.array(pos, dtype=np.float64), np.array(neg, dtype=np.float64)


def roc_sweep(pos, neg, grid=4001):
    thresholds = np.quantile(np.concatenate([pos, neg]), np.linspace(0.0, 1.0, grid))
    thresholds = np.unique(thresholds)
    neg_sorted, pos_sorted = np.sort(neg), np.sort(pos)
    far = 1.0 - np.searchsorted(neg_sorted, thresholds, side="left") / len(neg)
    tar = 1.0 - np.searchsorted(pos_sorted, thresholds, side="left") / len(pos)
    return thresholds, far, tar


def _auc(pos, neg):
    scores = np.concatenate([pos, neg])
    order = np.argsort(scores, kind="mergesort")
    ordered = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1] == ordered[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n_pos, n_neg = len(pos), len(neg)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_metrics(pos, neg, far_targets):
    thresholds, far, tar = roc_sweep(pos, neg)
    best_acc, best_i = -1.0, 0
    for i in range(0, len(thresholds), 7):  # subsample for the accuracy scan
        acc = (tar[i] * len(pos) + (1.0 - far[i]) * len(neg)) / (len(pos) + len(neg))
        if acc > best_acc:
            best_acc, best_i = acc, i

    targets = []
    for target in far_targets:
        ok = np.where(far <= target)[0]
        if len(ok) == 0:
            targets.append({"far_target": target, "threshold": None, "far": None,
                            "tar": None, "frr": None})
            continue
        j = int(ok[0])  # smallest threshold meeting FAR <= target -> highest TAR
        targets.append({
            "far_target": float(target),
            "threshold": float(thresholds[j]),
            "far": float(far[j]),
            "tar": float(tar[j]),
            "frr": float(1.0 - tar[j]),
        })

    return {
        "positives": int(len(pos)),
        "negatives": int(len(neg)),
        "auc": _auc(pos, neg),
        "best_accuracy": float(best_acc),
        "best_threshold": float(thresholds[best_i]),
        "targets": targets,
        "mean_pos": float(pos.mean()),
        "mean_neg": float(neg.mean()),
    }


# --------------------------------------------------------------------------- model io
def load_model_from_ckpt(path, device="cuda"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt.get("arch", "resnet34"),
                        ckpt.get("embedding_size", 512),
                        ckpt.get("dropout", 0.4),
                        ckpt.get("size", 112))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt


def evaluate_pairs(model, pairs_path, cfg, device="cuda", limit=0, batch_size=64, workers=0,
                   return_scores=False):
    t0 = time.time()
    pairs = read_pairs(pairs_path)
    if limit:
        pairs = pairs[:limit]
    pairs = [(_resolve(a, cfg), _resolve(b, cfg), label) for a, b, label in pairs]

    paths, seen = [], set()
    for a, b, _ in pairs:
        for p in (a, b):
            if p not in seen:
                seen.add(p)
                paths.append(p)

    embeddings = embed_paths(model, paths, cfg, device, batch_size=batch_size, workers=workers)
    pos, neg = pair_scores(embeddings, paths, pairs)
    metrics = compute_metrics(pos, neg, cfg["eval"]["far_targets"])
    metrics["seconds"] = round(time.time() - t0, 1)
    if return_scores:
        return metrics, pos, neg
    return metrics


# --------------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description="Evaluate a checkpoint on a pairs file")
    ap.add_argument("--config", default=None)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--far", nargs="+", type=float, default=None,
                    help="override the FAR targets from config, e.g. --far 0.01 0.001")
    ap.add_argument("--write-threshold", action="store_true",
                    help="store the threshold for the first FAR target in config.json")
    ap.add_argument("--save-scores", action="store_true",
                    help="save the raw pair scores (.npz) for ROC/histogram plots")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.far:
        cfg["eval"]["far_targets"] = list(args.far)
    device = pick_device(args.device)
    model, ckpt = load_model_from_ckpt(args.ckpt, device)

    t0 = time.time()
    m, pos_scores, neg_scores = evaluate_pairs(
        model, args.pairs, cfg, device, limit=args.limit,
        batch_size=args.batch_size, workers=args.workers, return_scores=True)
    m["seconds"] = round(time.time() - t0, 1)
    m["checkpoint"] = str(args.ckpt)
    m["pairs"] = str(args.pairs)
    m["epoch"] = ckpt.get("epoch")

    runs = cfg["paths"]["runs"]
    runs.mkdir(parents=True, exist_ok=True)
    out = runs / f"eval_{Path(args.pairs).stem}.json"
    out.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")

    if args.save_scores:
        scores_path = runs / f"eval_{Path(args.pairs).stem}_scores.npz"
        np.savez(scores_path, pos=pos_scores, neg=neg_scores)
        print(f"scores -> {scores_path}")

    print(f"\npairs: {m['positives']} positive / {m['negatives']} negative   epoch: {m['epoch']}")
    print(f"AUC            : {m['auc']:.4f}")
    print(f"best accuracy  : {m['best_accuracy']:.4f}  at threshold {m['best_threshold']:.4f}")
    for t in m["targets"]:
        if t["threshold"] is None:
            print(f"FAR <= {t['far_target']:g} : not reachable with these pairs")
        else:
            print(f"FAR {t['far']:.4g} (target {t['far_target']:g})  "
                  f"TAR {t['tar']:.4f}  FRR {t['frr']:.4f}  threshold {t['threshold']:.4f}")
    print(f"metrics -> {out}")

    first = next((t for t in m["targets"] if t["threshold"] is not None), None)
    if args.write_threshold and first:
        cfg["eval"]["threshold"] = round(first["threshold"], 4)
        save_config(cfg, args.config)
        print(f"threshold {cfg['eval']['threshold']} written to "
              f"{Path(args.config).name if args.config else 'config.json'}")


if __name__ == "__main__":
    main()
