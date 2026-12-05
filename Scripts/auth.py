"""Step 3: enroll people and verify new photos.

Pipeline (identical to preprocessing, as the PDF requires):
  detect face (YuNet) -> 5 landmarks -> align_face() -> 112x112 -> ResNet -> L2 norm
  comparison = cosine similarity against the stored, averaged embedding.
"""

import argparse
import glob
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, pick_device  # noqa: E402
from face_align import align_face, crop_bbox, landmarks_valid  # noqa: E402
from model import build_model  # noqa: E402


# --------------------------------------------------------------------------- helpers
def load_detector(cfg):
    path = cfg["paths"]["detector"]
    if not Path(path).exists():
        raise SystemExit(
            f"missing face detector model: {path}\n"
            "download it once with:\n"
            "  Invoke-WebRequest -Uri https://github.com/opencv/opencv_zoo/raw/main/"
            "models/face_detection_yunet/face_detection_yunet_2023mar.onnx -OutFile "
            f"'{path}'"
        )
    create = getattr(cv2, "FaceDetectorYN_create", None) or cv2.FaceDetectorYN.create
    return create(str(path), "", (320, 320), 0.9, 0.3, 5000)


def detect_largest(img, detector):
    h, w = img.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(img)
    if faces is None or len(faces) == 0:
        return None
    row = max(faces, key=lambda f: f[2] * f[3])  # largest box
    box = row[:4].astype(np.float32)
    pts = row[4:14].reshape(5, 2).astype(np.float32)
    # Our template expects points ordered left-to-right from the viewer's side.
    # Sorting by x makes us independent of the detector's eye/mouth convention.
    eyes = sorted(pts[:2].tolist(), key=lambda p: p[0])
    mouth = sorted(pts[3:5].tolist(), key=lambda p: p[0])
    ordered = np.array([eyes[0], eyes[1], pts[2].tolist(), mouth[0], mouth[1]], np.float32)
    return box, ordered


def align_from_photo(img, detector, cfg):
    found = detect_largest(img, detector)
    if found is None:
        return None, None
    box, pts = found
    if landmarks_valid(pts):
        face = align_face(img, pts)
        if face is not None:
            return face, pts
    x, y, w, h = box
    return crop_bbox(img, x, y, w, h), pts


def to_tensor(face_bgr, cfg):
    img = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    img = (img - cfg["data"]["mean"]) / cfg["data"]["std"]
    return torch.from_numpy(np.ascontiguousarray(np.transpose(img, (2, 0, 1)))).unsqueeze(0)


@torch.no_grad()
def embed_batch(model, faces, cfg, device):
    batch = torch.cat([to_tensor(f, cfg) for f in faces], 0).to(device)
    with torch.amp.autocast("cuda", enabled=(device == "cuda")):
        emb = model(batch)
    emb = F.normalize(emb.float(), dim=1).cpu().numpy()
    return emb


def load_encoder(ckpt, cfg, device):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck.get("arch", cfg["model"]["arch"]),
                        ck.get("embedding_size", cfg["model"]["embedding_size"]),
                        ck.get("dropout", cfg["model"].get("dropout", 0.4)),
                        ck.get("size", cfg["data"]["size"]))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return model


def annotate(img, pts, path):
    out = img.copy()
    if pts is not None:
        for i, (x, y) in enumerate(pts):
            cv2.circle(out, (int(x), int(y)), 3, (0, 255, 0), -1)
            cv2.putText(out, str(i + 1), (int(x) + 4, int(y) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite(str(path), out)
    print(f"detection check -> {path}")


# --------------------------------------------------------------------------- commands
def cmd_enroll(args, cfg, device, model, detector):
    photos = []
    for pattern in args.photos:
        photos += sorted(glob.glob(pattern))
    if not photos:
        raise SystemExit("no photos matched " + " ".join(args.photos))

    vectors, used, skipped = [], [], 0
    for p in photos:
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            print(f"  skip (unreadable): {p}")
            skipped += 1
            continue
        face, pts = align_from_photo(img, detector, cfg)
        if face is None:
            print(f"  skip (no face): {p}")
            skipped += 1
            continue
        if args.detect_check and len(used) == 0:
            out = cfg["paths"]["runs"] / "detect_check.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            annotate(img, pts, out)
        vectors.append(embed_batch(model, [face], cfg, device)[0])
        used.append(p)

    if not vectors:
        raise SystemExit("no usable photos (no face detected)")

    mean = np.mean(vectors, axis=0)
    mean /= max(1e-12, float(np.linalg.norm(mean)))
    out_dir = cfg["paths"]["enrolled"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.name}.npz"
    np.savez(out_path, emb=mean.astype(np.float32), photos=np.array(used), skipped=skipped)
    print(f"enrolled {args.name}: {len(used)} photos used, {skipped} skipped -> {out_path}")


def _threshold(args, cfg, stored=None):
    if args.threshold is not None:
        return float(args.threshold)
    if stored is not None:
        return float(stored)
    return cfg.get("eval", {}).get("threshold")


def cmd_verify(args, cfg, device, model, detector):
    path = cfg["paths"]["enrolled"] / f"{args.name}.npz"
    if not path.exists():
        raise SystemExit(f"not enrolled: {path}")

    img = cv2.imread(args.photo, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {args.photo}")
    face, pts = align_from_photo(img, detector, cfg)
    if face is None:
        raise SystemExit("no face detected in the photo")
    if args.detect_check:
        out = cfg["paths"]["runs"] / "detect_check.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        annotate(img, pts, out)

    emb = embed_batch(model, [face], cfg, device)[0]
    stored = np.load(path)["emb"]
    similarity = float(np.dot(stored, emb))

    thr = _threshold(args, cfg)
    print(f"similarity({args.name}, photo) = {similarity:.4f}")
    if thr is None:
        print("no threshold configured: run eval_pairs.py --write-threshold first")
        return
    print(f"threshold = {thr:.4f}  ->  {'ACCEPT' if similarity >= thr else 'REJECT'}")


def cmd_identify(args, cfg, device, model, detector):
    img = cv2.imread(args.photo, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {args.photo}")
    face, pts = align_from_photo(img, detector, cfg)
    if face is None:
        raise SystemExit("no face detected in the photo")
    if args.detect_check:
        out = cfg["paths"]["runs"] / "detect_check.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        annotate(img, pts, out)

    emb = embed_batch(model, [face], cfg, device)[0]
    gallery = sorted(cfg["paths"]["enrolled"].glob("*.npz"))
    if not gallery:
        raise SystemExit("nobody is enrolled yet")

    scores = []
    for g in gallery:
        scores.append((float(np.dot(np.load(g)["emb"], emb)), g.stem))
    scores.sort(reverse=True)
    thr = _threshold(args, cfg)
    print("nearest enrolled people:")
    for s, name in scores[:5]:
        verdict = "" if thr is None else ("  accept" if s >= thr else "  reject")
        print(f"  {name:20s} {s:.4f}{verdict}")
    if thr is None:
        print("no threshold configured: run eval_pairs.py --write-threshold first")


# --------------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description="Enroll / verify faces with the trained encoder")
    ap.add_argument("--config", default=None)
    ap.add_argument("--ckpt", default="runs/best.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--detect-check", action="store_true", help="save an annotated detection image")
    sub = ap.add_subparsers(dest="command", required=True)

    p_enroll = sub.add_parser("enroll", help="average 3-5 photos into one stored embedding")
    p_enroll.add_argument("--name", required=True)
    p_enroll.add_argument("--photos", nargs="+", required=True, help="file paths or globs")

    p_verify = sub.add_parser("verify", help="1:1 check of a photo against a name")
    p_verify.add_argument("--name", required=True)
    p_verify.add_argument("--photo", required=True)

    p_id = sub.add_parser("identify", help="1:N nearest enrolled person")
    p_id.add_argument("--photo", required=True)

    args = ap.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device)
    ckpt = Path(args.ckpt)
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt
    if not ckpt.exists():
        raise SystemExit(f"missing checkpoint {ckpt}; train first or pass --ckpt")

    model = load_encoder(ckpt, cfg, device)
    detector = load_detector(cfg)

    if args.command == "enroll":
        cmd_enroll(args, cfg, device, model, detector)
    elif args.command == "verify":
        cmd_verify(args, cfg, device, model, detector)
    else:
        cmd_identify(args, cfg, device, model, detector)


if __name__ == "__main__":
    main()
