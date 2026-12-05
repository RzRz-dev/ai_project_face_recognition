"""Train the face encoder with ArcFace loss.

Memory safety for a 12 GB GPU / 16 GB RAM machine:
  * AMP with the loss computed in float32
  * batch size auto-halves and the epoch restarts if CUDA runs out of memory
  * no dataset is held in RAM (the index CSV is read lazily)
  * --smoke runs ~30 batches and prints peak VRAM and an ETA, then exits
"""

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcface import ArcFace  # noqa: E402
from common import ROOT, load_config, pick_device, set_seed  # noqa: E402
from dataset import AlignedFaces, make_loader  # noqa: E402
from eval_pairs import evaluate_pairs  # noqa: E402
from model import build_model  # noqa: E402


def lr_factor(epoch, warmup, total):
    if warmup and epoch < warmup:
        return (epoch + 1) / float(warmup)
    progress = (epoch - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def save_ckpt(path, model, head, arch, emb, dropout, size, epoch, metric):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "head": head.state_dict(),
        "arch": arch,
        "embedding_size": emb,
        "dropout": dropout,
        "size": size,
        "epoch": epoch,
        "metric": metric,
    }, path)


def main():
    ap = argparse.ArgumentParser(description="Train ResNet + ArcFace on aligned crops")
    ap.add_argument("--config", default=None)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=0, help="max training images (debug)")
    ap.add_argument("--smoke", action="store_true", help="30 batches, report VRAM and ETA")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["train"]["batch_size"] = args.batch_size
    if args.num_workers >= 0:
        cfg["train"]["num_workers"] = args.num_workers

    device = pick_device(args.device)
    amp = bool(cfg["train"].get("amp", True)) and device == "cuda"
    set_seed(cfg["train"]["seed"])
    torch.backends.cudnn.benchmark = True

    index_train = cfg["paths"]["index"] / "train.csv"
    if not index_train.exists():
        raise SystemExit(f"missing {index_train}; run: python Scripts/index_dataset.py")

    ds = AlignedFaces(index_train, cfg["paths"]["aligned"],
                      size=cfg["data"]["size"], mean=cfg["data"]["mean"], std=cfg["data"]["std"],
                      train=True, limit=args.limit, seed=cfg["train"]["seed"])
    num_classes = max(label for label, _ in ds.rows) + 1
    print(f"train images: {len(ds)}   identities: {num_classes}   device: {device}   amp: {amp}")

    arch = cfg["model"]["arch"]
    emb = cfg["model"]["embedding_size"]
    dropout = cfg["model"].get("dropout", 0.4)
    size = cfg["data"]["size"]

    model = build_model(arch, emb, dropout, size).to(device)
    head = ArcFace(emb, num_classes, cfg["train"]["arcface_s"], cfg["train"]["arcface_m"]).to(device)
    n_params = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in head.parameters())
    print(f"model: {arch}, embedding {emb}, parameters {n_params / 1e6:.2f}M")

    params = list(model.parameters()) + list(head.parameters())
    opt = SGD(params, lr=cfg["train"]["lr"], momentum=cfg["train"]["momentum"],
              weight_decay=cfg["train"]["weight_decay"])
    epochs = cfg["train"]["epochs"]
    warmup = cfg["train"].get("warmup_epochs", 0)
    m_target = float(cfg["train"]["arcface_m"])
    m_warmup = int(cfg["train"].get("arcface_m_warmup", 0))
    sched = LambdaLR(opt, lr_lambda=lambda e: lr_factor(e, warmup, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    runs = cfg["paths"]["runs"]
    runs.mkdir(parents=True, exist_ok=True)
    ckpt_last, ckpt_best = runs / "last.pt", runs / "best.pt"
    log_path = runs / "log.csv"

    start_epoch, best_metric, stale = 0, -1.0, 0
    if args.resume and ckpt_last.exists():
        ck = torch.load(ckpt_last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if "head" in ck:
            head.load_state_dict(ck["head"])
        start_epoch = ck.get("epoch", 0) + 1
        best_metric = ck.get("metric", -1.0)
        for _ in range(start_epoch):
            sched.step()
        print(f"resumed from {ckpt_last} at epoch {start_epoch}")
    elif not args.smoke and log_path.exists():
        log_path.unlink()

    batch_size = cfg["train"]["batch_size"]
    accum = max(1, cfg["train"].get("grad_accum", 1))
    workers = cfg["train"]["num_workers"]
    max_batches = 30 if args.smoke else 0
    far_target = cfg["eval"]["far_targets"][0]
    pairs_val = cfg["paths"]["pairs_val"]

    if args.smoke:
        torch.cuda.reset_peak_memory_stats() if device == "cuda" else None

    # fixed batch used to detect embedding collapse at eval time
    probe_x = next(iter(make_loader(ds, 64, False, 0, seed=123)))[0]

    for epoch in range(start_epoch, epochs):
        if m_warmup:
            head.m = m_target * min(1.0, (epoch + 1) / m_warmup)
        while True:
            loader = make_loader(ds, batch_size, True, workers, seed=cfg["train"]["seed"] + epoch)
            model.train()
            head.train()
            opt.zero_grad(set_to_none=True)
            running, seen, t0 = 0.0, 0, time.time()
            t_warm = None
            restarted = False
            step = -1
            try:
                for step, (x, y) in enumerate(loader):
                    if max_batches and step >= max_batches:
                        break
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=amp):
                        emb_vec = model(x)
                    loss = head(emb_vec, y)  # ArcFace does its angle math in fp32
                    scaler.scale(loss / accum).backward()
                    if (step + 1) % accum == 0:
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(params, 5.0)
                        scaler.step(opt)
                        scaler.update()
                        opt.zero_grad(set_to_none=True)
                    running += loss.item()
                    seen += x.size(0)
                    if step == 4:  # ignore the CUDA/cuDNN warm-up in the ETA
                        t_warm = time.time()
                    if step % 20 == 0:
                        img_s = seen / max(1e-6, time.time() - t0)
                        print(f"  epoch {epoch + 1}/{epochs}  step {step}  "
                              f"loss {running / (step + 1):.4f}  {img_s:.0f} img/s", flush=True)
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                torch.cuda.empty_cache()
                batch_size = max(8, batch_size // 2)
                print(f"!! CUDA out of memory: batch size -> {batch_size}, restarting epoch",
                      flush=True)
                restarted = True
            if not restarted:
                break

        if max_batches:
            elapsed = time.time() - t0
            n_batches = step + 1
            if t_warm is not None and n_batches > 5:
                per_batch = (time.time() - t_warm) / (n_batches - 4)
            else:
                per_batch = elapsed / max(1, n_batches)
            peak = (torch.cuda.max_memory_allocated() / 2 ** 30) if device == "cuda" else 0.0
            total_batches = max(1, len(ds) // batch_size)
            print(f"\nsmoke ok: {n_batches} batches in {elapsed:.1f}s "
                  f"({per_batch * 1000:.0f} ms/batch), peak VRAM {peak:.2f} GiB")
            print(f"estimated epoch: {per_batch * total_batches / 60:.1f} min "
                  f"({total_batches} batches at batch {batch_size})")
            if pairs_val.exists():
                m = evaluate_pairs(model, pairs_val, cfg, device, limit=200)
                n_pairs = m["positives"] + m["negatives"]
                print(f"validation path ok: AUC {m['auc']:.3f} on {n_pairs} pairs")
            return

        train_loss = running / max(1, step + 1)

        metric = float("nan")
        tar_at_far = float("nan")
        if pairs_val.exists():
            m = evaluate_pairs(model, pairs_val, cfg, device, limit=cfg["eval"]["val_pairs"])
            metric = m["auc"]  # selection metric: smooth, no threshold quantization
            target = next((t for t in m["targets"] if t["far_target"] == far_target), None)
            tar_at_far = target["tar"] if target and target["tar"] is not None else float("nan")
            print(f"epoch {epoch + 1}: loss {train_loss:.4f}  AUC {metric:.4f}  "
                  f"TAR@FAR{far_target:g} {tar_at_far:.4f}  ({m['seconds']:.0f}s)")
        else:
            print(f"epoch {epoch + 1}: loss {train_loss:.4f}  (no val pairs: {pairs_val})")

        sched.step()
        save_ckpt(ckpt_last, model, head, arch, emb, dropout, size, epoch, best_metric)

        improved = metric == metric and metric > best_metric
        if improved:
            best_metric, stale = metric, 0
            save_ckpt(ckpt_best, model, head, arch, emb, dropout, size, epoch, best_metric)
            print(f"  new best AUC {best_metric:.4f} -> {ckpt_best}")
        else:
            stale += 1

        with open(log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if f.tell() == 0:
                w.writerow(["epoch", "lr", "train_loss", "auc", "tar_target", "tar", "batch_size"])
            w.writerow([epoch + 1, f"{opt.param_groups[0]['lr']:.6f}", f"{train_loss:.6f}",
                        f"{metric:.6f}" if metric == metric else "",
                        far_target, f"{tar_at_far:.6f}" if tar_at_far == tar_at_far else "",
                        batch_size])

        # collapse guard: a dead embedding space must not burn hours of GPU
        model.eval()
        with torch.no_grad():
            probe_emb = F.normalize(model(probe_x.to(device)), dim=1)
        probe_cos = probe_emb @ probe_emb.T
        n_probe = probe_cos.size(0)
        off = probe_cos[~torch.eye(n_probe, dtype=torch.bool, device=probe_cos.device)]
        diversity = float(off.mean())
        print(f"  diversity: mean off-diagonal cosine {diversity:+.3f} "
              f"(healthy < 0.5, collapsed > 0.99)  margin m={head.m:.3f}")

        if diversity > 0.99:
            print("!! embedding collapse detected - stopping (checkpoint kept)")
            break
        if epoch >= 1 and metric == metric and metric < 0.55:
            print(f"!! validation AUC {metric:.3f} is at chance after {epoch + 1} epochs - "
                  "stopping (checkpoint kept)")
            break

        if stale >= cfg["train"]["patience"]:
            print(f"early stop: no improvement for {stale} epochs")
            break

    print(f"done. best AUC = {best_metric:.4f} (TAR@FAR{far_target:g} reported in log) -> {ckpt_best}")


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
