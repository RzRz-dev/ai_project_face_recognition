"""Build the Hugging Face bundle and upload it.

    python Scripts/publish_hf.py --build-only     # create hf_model/ and review it
    python Scripts/publish_hf.py                  # build + upload

The uploaded checkpoint is the encoder only (the ArcFace head is training
scaffolding). The model card is generated from the measured JSON artifacts, so
the numbers on the Hub cannot drift from the local results.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "hf_model"
REPO = "RzRz-Dev/vggface2-arcface-resnet34"
TITLE = "VGGFace2 ArcFace — ResNet-34 face verification encoder"
NUM_CLASSES = 8531  # identities in the training run that produced this checkpoint


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tar_at(metrics, target):
    return next(t for t in metrics["targets"] if abs(t["far_target"] - target) < 1e-12)


def build_bundle():
    import torch
    from model import build_model

    OUT.mkdir(exist_ok=True)

    ck = torch.load(ROOT / "runs8k" / "best.pt", map_location="cpu", weights_only=False)
    encoder = {k: ck[k] for k in ("model", "arch", "embedding_size", "dropout",
                                  "size", "epoch", "metric")}
    torch.save(encoder, OUT / "encoder.pt")

    model = build_model(ck["arch"], ck["embedding_size"], ck["dropout"], ck["size"])
    n_enc = sum(p.numel() for p in model.parameters())
    n_buf = sum(b.numel() for b in model.buffers())
    n_head = NUM_CLASSES * ck["embedding_size"]

    def group(prefix):
        return sum(p.numel() for n, p in model.named_parameters()
                   if n == prefix or n.startswith(prefix + "."))

    blocks = {"stem": group("stem"), "s1": group("stages.0"), "s2": group("stages.1"),
              "s3": group("stages.2"), "s4": group("stages.3"), "head": group("head")}

    print(f"encoder.pt           {encoder['arch']}  epoch {encoder['epoch'] + 1}  "
          f"{n_enc/1e6:.2f}M params  (+{n_head/1e6:.2f}M head, {n_buf} buffers)")

    shutil.copy2(ROOT / "Scripts" / "model.py", OUT / "model.py")
    shutil.copy2(ROOT / "Scripts" / "config8k.json", OUT / "config8k.json")
    fig = ROOT / "paper" / "figures" / "architecture.png"
    if fig.exists():
        shutil.copy2(fig, OUT / "architecture.png")
    summary = ROOT / "docs" / "model_summary.txt"
    if summary.exists():
        shutil.copy2(summary, OUT / "model_summary.txt")

    runs = [("900", ROOT / "runs"), ("5,900", ROOT / "runs6k"), ("8,531", ROOT / "runs8k")]
    rows = []
    for name, folder in runs:
        m = read_json(folder / "eval_pairs_test_big.json")
        t1, t01 = tar_at(m, 0.01), tar_at(m, 0.001)
        rows.append(f"| {name} | {m['auc']:.4f} | {t1['tar']:.1%} | {t1['frr']:.1%} | "
                    f"{t01['tar']:.1%} | {m['best_accuracy']:.1%} |")
    table = "\n".join(rows)

    best = read_json(ROOT / "runs8k" / "eval_pairs_test_big.json")
    demo = read_json(ROOT / "runs8k" / "eval_demographics.json")
    ident = read_json(ROOT / "runs8k" / "eval_identification.json")
    cfg = read_json(ROOT / "Scripts" / "config8k.json")
    t1 = tar_at(best, 0.01)
    male, female = demo["groups"]["male"], demo["groups"]["female"]

    card = f"""---
license: other
library_name: pytorch
tags:
- face-recognition
- face-verification
- arcface
- vggface2
- resnet34
- pytorch
datasets:
- VGGFace2
metrics:
- auc
---

# {TITLE}

A ResNet-34 encoder trained **from scratch** on VGGFace2 with the ArcFace loss, for
face verification and identification. It maps an aligned 112×112 face to a 512-d
unit vector; equal people land close together, different people far apart.

Trained on a single RTX 3060 (12 GB) in ~4.3 h; peak VRAM 3.0 GiB at batch 128.

## Team — Equipo Rocket

- Sofia Ropero Rodriguez
- Brandon Losada Socha
- Fabian Rozo Rodriguez

## Results

Evaluation protocol: **40,000 pairs from the 500 held-out VGGFace2 test identities**
(20,000 same-person, 20,000 different-person). Those identities were never seen in
training.

| Trained on (identities) | AUC | TAR @ FAR 1% | FRR @ FAR 1% | TAR @ FAR 0.1% | Max accuracy |
|---|---|---|---|---|---|
{table}

The released checkpoint is the **8,531-identity** model. Operating threshold for
FAR = 1%: **{cfg['eval']['threshold']}** ({t1['tar']:.1%} of genuine attempts accepted,
{t1['far']:.2%} of impostor attempts accepted).

Identification (closed set, 200 identities, 4-photo gallery): **rank-1
{ident['rank1']:.1%}**, rank-5 {ident['rank5']:.1%}.

Gender breakdown at the same global threshold: male TAR {male['tar']:.1%} / FAR
{male['far']:.2%}, female TAR {female['tar']:.1%} / FAR {female['far']:.2%}.

![architecture](architecture.png)

## Model size and hyperparameters

| Component | Parameters |
|---|---|
| Encoder (released) | **{n_enc:,}** ({n_enc/1e6:.2f}M) |
| ArcFace head (training only) | {n_head:,} ({n_head/1e6:.2f}M) = {NUM_CLASSES:,} × {ck['embedding_size']} |
| **Total at training** | **{n_enc + n_head:,}** ({(n_enc + n_head)/1e6:.2f}M) |
| BatchNorm buffers | {n_buf:,} (running statistics, not parameters) |

Per block: stem {blocks['stem']:,} · stage 1 {blocks['s1']:,} · stage 2 {blocks['s2']:,} ·
stage 3 {blocks['s3']:,} · stage 4 {blocks['s4']:,} · embedding head {blocks['head']:,}.

| Group | Values |
|---|---|
| Model | `{ck['arch']}`, embedding {ck['embedding_size']}, dropout {ck['dropout']} |
| Training | {cfg['train']['epochs']} epochs · batch {cfg['train']['batch_size']} · SGD lr {cfg['train']['lr']}, momentum {cfg['train']['momentum']}, weight decay {cfg['train']['weight_decay']} · {cfg['train']['warmup_epochs']}-epoch warm-up then cosine · AMP · ArcFace m={cfg['train']['arcface_m']}, s={cfg['train']['arcface_s']} with margin warm-up over {cfg['train']['arcface_m_warmup']} epochs · early stop patience {cfg['train']['patience']} on validation AUC · seed {cfg['train']['seed']} |
| Preprocessing | {cfg['data']['size']}×{cfg['data']['size']}, (x − {cfg['data']['mean']}) / {cfg['data']['std']}, horizontal flip only |
| Inference | L2-normalised cosine, threshold {cfg['eval']['threshold']} (FAR 1%) |

## Files

| File | Content |
|---|---|
| `encoder.pt` | `{{"model": state_dict, "arch", "embedding_size", "dropout", "size", "epoch", "metric"}}` |
| `model.py` | the `ResNetFace` definition needed to rebuild the network |
| `config8k.json` | preprocessing constants, hyper-parameters, chosen threshold |
| `model_summary.txt` | per-layer shapes and parameter counts |

## Usage

```python
import torch
from model import build_model

ck = torch.load("encoder.pt", map_location="cpu", weights_only=False)
model = build_model(ck["arch"], ck["embedding_size"], ck["dropout"], ck["size"]).eval()
model.load_state_dict(ck["model"])

# preprocessing: align the face to the ArcFace 112x112 template first, then
x = torch.from_numpy(face_rgb_chw)          # float32, RGB
x = (x - 127.5) / 128.0
with torch.no_grad():
    embedding = torch.nn.functional.normalize(model(x.unsqueeze(0)), dim=1)

similarity = float(embedding @ enrolled_embedding.T)   # cosine, accept if >= {cfg['eval']['threshold']}
```

Alignment is part of the model's contract: the 5 reference points for 112×112 are
left eye (38.29, 51.70), right eye (73.53, 51.50), nose (56.03, 71.74), left mouth
corner (41.55, 92.37), right mouth corner (70.73, 92.20). Using a different
alignment will quietly degrade accuracy.

## Training

ArcFace (m=0.5, s=64) with margin warm-up, SGD 0.9, weight decay 5e-4, lr 0.03,
warm-up + cosine, AMP, batch 128, 18 epochs, early stopping on validation AUC.
5,900 identities / 295k images for the reported run lineage; the released model
uses 8,531 identities (426k crops, 50 per identity).

Code: https://github.com/RzRz-dev/ai_project_face_recognition

## Limitations

- **No liveness detection.** A printed photo or a screen replay of an enrolled
  person would be accepted.
- **Demographics: gender only.** Age, pose and skin tone are not labelled in
  VGGFace2, so behaviour for those groups is unmeasured; the male/female gap above
  shows the system is not uniform.
- **Scale.** 8,631 identities but only 50 images each (426k of 3.14M available).
- **One global threshold**, evaluated on randomly sampled pairs, which are easier
  than real queries.
- VGGFace2 contains label noise, which slightly inflates error rates.
- Not a production biometric system.

## License and intended use

The weights are derived from **VGGFace2**, which is distributed for **research use
only**; the same restriction is intended here. Do not use this model for
surveillance, identity tracking, or any application that decides people's rights.
Research, coursework and demonstration only.
"""
    (OUT / "README.md").write_text(card, encoding="utf-8")
    print(f"README.md            {len(card)} chars")
    print(f"bundle               {OUT}")


def upload():
    from huggingface_hub import HfApi

    api = HfApi()
    user = api.whoami()["name"]
    repo_id = REPO if REPO.split("/")[0].lower() == user.lower() else f"{user}/vggface2-arcface-resnet34"
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    print(f"repo                 {repo_id}")
    api.upload_folder(folder_path=str(OUT), repo_id=repo_id, repo_type="model",
                      commit_message="Add ResNet-34 ArcFace encoder (8,531 identities) and model card")
    files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    print("uploaded files:", ", ".join(files))
    print(f"https://huggingface.co/{repo_id}")


def main():
    ap = argparse.ArgumentParser(description="Build and publish the HF bundle")
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()
    build_bundle()
    if not args.build_only:
        upload()


if __name__ == "__main__":
    main()
