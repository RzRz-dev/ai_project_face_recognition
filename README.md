# Face Authentication — VGGFace2

A complete face-verification pipeline trained **from scratch** on VGGFace2, following the
three steps of the project guide: align → encode/train → authenticate.

Everything runs on commodity hardware: one **RTX 3060 (12 GB)** and **16 GB RAM**. Training
uses ~3 GiB of VRAM, so the same code also runs inference on a laptop CPU.

## Team — Equipo Rocket

- Sofia Ropero Rodriguez
- Brandon Losada Socha
- Fabian Rozo Rodriguez

## Results

Three runs were evaluated on the identical protocol: **40,000 pairs from the 500 held-out
test identities** (20,000 same-person, 20,000 different-person). Those identities were never
seen during training.

| Trained on | Images | AUC | TAR @ FAR 1% | FRR @ FAR 1% | TAR @ FAR 0.1% | Rank-1 (1:N) | Threshold |
|---|---|---|---|---|---|---|---|
| 900 identities | 45,000 | 0.9462 | 63.65% | 36.35% | 40.65% | 95.5% | 0.3293 |
| 5,900 identities | 295,000 | 0.9718 | 83.11% | 16.89% | 72.10% | 98.5% | 0.2785 |
| **8,531 identities** | **426,550** | **0.9758** | **86.40%** | **13.60%** | **77.15%** | **98.5%** | 0.2517 |

- More identities help, with clear diminishing returns: 900 → 5,900 gives **+19.5** TAR
  points, 5,900 → 8,531 gives **+3.3**. Overall FRR drops from 36.4% to 13.6%.
- The gender gap in TAR narrows monotonically: 6.8 → 3.8 → 3.4 points. The FAR disparity
  does not move (female 2.02% vs male 1.20% in the final model) — a single global threshold
  cannot fix it.
- Rank-1 identification saturates at 98.5% (197/200) from 5,900 identities onward, so the
  pair metrics are the more sensitive measure at this scale.
- Checkpoints are **not** committed (147 MB each). The released 8,531-identity encoder
  lives on the Hugging Face Hub:
  [RzRz-Dev/vggface2-arcface-resnet34](https://huggingface.co/RzRz-Dev/vggface2-arcface-resnet34).
  Any number above can also be regenerated with the commands below.

## What the pipeline does

1. **Preprocess** — detect/crop every face to a 112×112 crop using a 5-point similarity
   transform onto the ArcFace reference template; fall back to the bounding box when the
   landmarks are unusable; log every fallback.
2. **Train** — ResNet-34 (34.13M parameters, stride-1 stem) with ArcFace loss
   (`m=0.5`, `s=64`), SGD, AMP, margin warm-up, early stopping on validation AUC.
3. **Authenticate** — YuNet detects the face, the *same* alignment module crops it, the
   encoder produces a 512-d embedding, and cosine similarity against the enrolled vector
   decides ACCEPT/REJECT.

## Model size and hyperparameters

| Component | Parameters | Notes |
|---|---|---|
| Encoder (released) | **34,131,776** (34.13M) | all trainable; 130.2 MiB in fp32 |
| ArcFace head | 4,367,872 (4.37M) | 8,531 × 512, training only |
| **Total at training** | **38,499,648** (38.50M) | |
| BatchNorm buffers | 18,343 | running mean/var, stored but not parameters |

| Block | Parameters | Share |
|---|---|---|
| stem (3×3, s1, 64) | 1,920 | <0.1% |
| stage 1 (×3, 64) | 226,368 | 0.7% |
| stage 2 (×4, 128) | 1,116,800 | 3.3% |
| stage 3 (×6, 256) | 6,823,680 | 20% |
| stage 4 (×3, 512) | 13,115,392 | 38% |
| embedding head (BN → FC 25,088→512 → BN) | 12,847,616 | 38% |

The single `Linear(25088, 512)` is 12.8M parameters — 38% of the encoder, larger than
all of stage 3. The full 108-layer breakdown is in
[`docs/model_summary.txt`](docs/model_summary.txt).

**Hyperparameters** (15 in `Scripts/config8k.json`, plus 3 inference settings):

| Group | Values |
|---|---|
| Model | `resnet34`, embedding 512, dropout 0.4 |
| Training | 18 epochs · batch 128 · grad accumulation 1 · 4 workers · SGD lr 0.03, momentum 0.9, weight decay 5e-4 · 2-epoch warm-up then cosine · AMP · ArcFace m=0.5, s=64, margin warm-up over 3 epochs · early stop patience 5 on validation AUC · seed 42 |
| Preprocessing (fixed by the alignment contract) | 112×112, mean 127.5, std 128, horizontal flip only |
| Inference | L2-normalised cosine, threshold 0.2517 (FAR 1%) |

Outside the config, set on the preprocessing command line: `--subset-ids 8631`,
`--max-per-id 50`, `--val-ids 100`, plus the 5-point reference template in `face_align.py`.

Three hyperparameters decided this result: **lr** (0.1 collapsed the model into identical
embeddings; 0.03 did not), **margin warm-up** (made 8,531 classes trainable), and
**selecting checkpoints on validation AUC** (loss fell to 1.8 while accuracy stopped
improving, so selecting on loss would have shipped a worse model).

## Repository layout

```
Scripts/
  face_align.py             alignment module (5-point similarity transform, 112x112)
  preprocess_vggface2.py    Step 1: raw VGGFace2 -> aligned crops (resumable, parallel)
  make_pairs.py             Step 1: positive/negative pairs files
  index_dataset.py          scan aligned crops -> index CSV (label,path)
  model.py                  ResNet-18/34/50 for 112x112, ArcFace-style stem
  arcface.py                ArcFace loss (m=0.5, s=64), angle math in fp32
  dataset.py                lazy JPEG decode, horizontal flip only
  train.py                  Step 2: AMP + SGD + cosine, margin warm-up, guards
  eval_pairs.py             ROC / FAR / FRR / TAR, threshold selection
  auth.py                   Step 3: detect (YuNet) -> align -> enroll / verify / identify
  eval_demographics.py      gender breakdown with Wilson confidence intervals
  eval_identification.py    closed-set 1:N rank-1 / rank-5
  make_figures.py           architecture figure + per-layer model table
  config.json               900-identity run (paths, hyper-parameters, threshold)
  config6k.json             5,900-identity run (separate embedding space)
  config8k.json             8,531-identity run (separate embedding space)
  README.md                 every script and every function explained
docs/                       pipeline diagrams (Mermaid), model summary
notebooks/                  walkthrough, results/figures, demo
paper/figures/              architecture figure (300 dpi)
runs/, runs6k/              metrics per run (log.csv, eval_*.json) - no weights
```

## Released model

The 8,531-identity encoder is published on the Hugging Face Hub, so the demo can run
without training anything:

```powershell
uv pip install --python .venv\Scripts\python.exe huggingface_hub
.venv\Scripts\hf.exe download RzRz-Dev/vggface2-arcface-resnet34 encoder.pt --local-dir runs8k

.venv\Scripts\python Scripts\auth.py --config Scripts\config8k.json `
  --ckpt runs8k\encoder.pt verify --name alice --photo "photos\alice\test.jpg"
```

`encoder.pt` is the encoder only (the ArcFace head is dropped) and loads with the same
`load_model_from_ckpt()` used everywhere else. Model card, usage snippet and limitations:
<https://huggingface.co/RzRz-Dev/vggface2-arcface-resnet34>

## Requirements

| | |
|---|---|
| Python | 3.12 |
| PyTorch | 2.11 + cu128 (CPU-only wheel works for inference) |
| GPU | 12 GB recommended; ~3 GiB actually used at batch 128 |
| Disk | ~90 GB with VGGFace2 extracted (~37 GB archive + ~53 GB images) |

## Quickstart

### 0. Get the data

VGGFace2 is **not** included (research license, ~36 GB). Download it from the official
source (torrent) and place the archives under `Data/VGG-Face2/`:

```
Data/VGG-Face2/
  data/vggface2_train.tar.gz        8,631 identities, 3,141,890 images
  data/vggface2_test.tar.gz           500 identities,   169,396 images
  data/train_list.txt, test_list.txt
  meta/bb_landmark.tar.gz           loose_bb_*.csv and loose_landmark_*.csv
```

### 1. Environment

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe opencv-python-headless numpy tqdm matplotlib huggingface_hub
```

### 2. Step 1 — preprocess

```powershell
# metadata (once)
tar -xzf Data\VGG-Face2\meta\bb_landmark.tar.gz -C Data\VGG-Face2\meta

# images (once, ~37 GB, ~27 min for train + 1 min for test)
New-Item -ItemType Directory -Force Data\VGG-Face2\raw | Out-Null
tar -xzf Data\VGG-Face2\data\vggface2_train.tar.gz -C Data\VGG-Face2\raw
tar -xzf Data\VGG-Face2\data\vggface2_test.tar.gz  -C Data\VGG-Face2\raw

# verify the landmark order on 40 images (expected: 1=left eye ... 5=right mouth)
.venv\Scripts\python Scripts\preprocess_vggface2.py --root Data\VGG-Face2\raw\train `
  --landmarks Data\VGG-Face2\meta\bb_landmark\loose_landmark_train.csv `
  --list Data\VGG-Face2\data\train_list.txt `
  --out Data\aligned --draw-check 40
```

Then align the training subset. To use **every** identity, drop `--subset-ids` and write to
`Data\aligned8k` (~11 min, 2.4 GB); for the 1,000-identity baseline use `--subset-ids 1000
--out Data\aligned`.

```powershell
# 5,900 train + 100 validation identities, 50 images each (~7 min)
# (drop --subset-ids and use --out Data\aligned8k for all 8,531, ~11 min)
.venv\Scripts\python Scripts\preprocess_vggface2.py --root Data\VGG-Face2\raw\train `
  --landmarks Data\VGG-Face2\meta\bb_landmark\loose_landmark_train.csv `
  --bbox Data\VGG-Face2\meta\bb_landmark\loose_bb_train.csv `
  --list Data\VGG-Face2\data\train_list.txt `
  --out Data\aligned6k --split-name train `
  --subset-ids 6000 --max-per-id 50 --val-ids 100 --workers 6 --seed 42

# full test set, 500 identities (~5 min)
.venv\Scripts\python Scripts\preprocess_vggface2.py --root Data\VGG-Face2\raw\test `
  --landmarks Data\VGG-Face2\meta\bb_landmark\loose_landmark_test.csv `
  --bbox Data\VGG-Face2\meta\bb_landmark\loose_bb_test.csv `
  --out Data\aligned --split-name test --min-imgs 1 --workers 6

# index + pairs
.venv\Scripts\python Scripts\index_dataset.py --aligned Data\aligned6k --out Data\index6k
.venv\Scripts\python Scripts\make_pairs.py --aligned Data\aligned6k\val --out Data\pairs_val_6k.txt
.venv\Scripts\python Scripts\make_pairs.py --aligned Data\aligned\test --out Data\pairs_test_big.txt --pairs 40000
```

Check `Data\aligned6k\_check\grid_train_guides.jpg`: the eyes should sit on the yellow
reference line in every tile.

### 3. Step 2 — train

```powershell
# memory probe first: 30 batches, prints peak VRAM and the ETA, saves nothing
.venv\Scripts\python Scripts\train.py --config Scripts\config6k.json --smoke

# real run (~9.5 min/epoch, early stop)
.venv\Scripts\python Scripts\train.py --config Scripts\config6k.json --epochs 20

# continue after an interruption (restores model *and* ArcFace head)
.venv\Scripts\python Scripts\train.py --config Scripts\config6k.json --resume
```

Outputs in `runs6k/`: `last.pt` (every epoch), `best.pt` (best validation AUC), `log.csv`.
For the 900-identity baseline omit `--config` (it defaults to `config.json`). For the
8,531-identity model use `--config Scripts\config8k.json` (18 epochs, 14.3 min/epoch).

Behaviour worth knowing:

- AMP on, loss computed in fp32; SGD 0.9, weight decay 5e-4, batch 128.
- Learning rate 0.03 for 5,900 identities (0.04 for the 900 baseline), warm-up then cosine.
- **Margin warm-up**: ArcFace margin ramps 0.17 → 0.33 → 0.5 over three epochs. Without it
  the 5,900-identity run collapsed (identical embeddings, AUC at chance).
- **Collapse guard**: every epoch prints the mean off-diagonal cosine of a fixed batch and
  aborts if it exceeds 0.99, or if validation AUC is still at chance after two epochs.
- On CUDA OOM the batch size halves and the epoch restarts (down to 8).
- Checkpoints are selected on validation AUC, never on training loss; early stop after 5
  epochs without improvement.

### 4. Step 3 — evaluate

```powershell
# 40k test pairs: AUC, FAR/FRR/TAR at 1% and 0.1%, writes the threshold to the config
.venv\Scripts\python Scripts\eval_pairs.py --config Scripts\config8k.json `
  --ckpt runs8k\best.pt --pairs Data\pairs_test_big.txt `
  --far 0.01 0.001 --save-scores --write-threshold

# gender breakdown at the chosen threshold
.venv\Scripts\python Scripts\eval_demographics.py --config Scripts\config8k.json `
  --ckpt runs8k\best.pt --pairs Data\pairs_test_big.txt

# closed-set 1:N over 200 identities (gallery: 4 photos each)
.venv\Scripts\python Scripts\eval_identification.py --config Scripts\config8k.json `
  --ckpt runs8k\best.pt --aligned Data\aligned --ids 200 --enroll 4
```

### 5. Step 3 — enroll, verify, identify

```powershell
# the detector (232 KB) is only needed for this step
Invoke-WebRequest -Uri https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx -OutFile Scripts\models\face_detection_yunet_2023mar.onnx

.venv\Scripts\python Scripts\auth.py --config Scripts\config8k.json --ckpt runs8k\best.pt `
  --detect-check enroll --name alice --photos "photos\alice\*.jpg"

.venv\Scripts\python Scripts\auth.py --config Scripts\config8k.json --ckpt runs8k\best.pt verify --name alice --photo "photos\alice\test.jpg"
.venv\Scripts\python Scripts\auth.py --config Scripts\config8k.json --ckpt runs8k\best.pt identify --photo "photos\alice\test.jpg"
```

`--detect-check` (a global flag, before the subcommand) saves an image with the detected
landmarks so you can verify the crop. Enroll with photos taken by the **same camera and
lighting** you will verify with — a domain change is the most common reason a live demo
scores far below the measured numbers.

## Three models, three embedding spaces

> **Do not mix them.** Embeddings from different checkpoints are incompatible.

| Run | Checkpoint | Config | Enrollments | Threshold |
|---|---|---|---|---|
| 900 identities | `runs/best.pt` | `Scripts/config.json` | `Data/enrolled/` | 0.3293 |
| 5,900 identities | `runs6k/best.pt` | `Scripts/config6k.json` | `Data/enrolled6k/` | 0.2785 |
| **8,531 identities** | `runs8k/best.pt` | `Scripts/config8k.json` | `Data/enrolled8k/` | 0.2517 |

Embeddings from different checkpoints are **incompatible**. Always pass the matching
`--config` and `--ckpt`, and never enroll with one model and verify with the other.

## Reading the numbers

- **AUC** — probability that a genuine pair scores higher than an impostor pair. Threshold-free.
- **FAR** — fraction of different-person pairs wrongly accepted (security cost).
- **FRR** — fraction of same-person pairs wrongly rejected (convenience cost).
- **TAR @ FAR 1%** — of 100 genuine attempts, how many pass while letting ~1 stranger in 100.
  This is the number that matters for authentication; a good AUC with a poor TAR@low-FAR
  means the error tail is what hurts.
- **Rank-1 (1:N)** — a *relative* measure (is the right person nearest?), so it is much higher
  than pair TAR. Do not compare the two directly.

FAR/FRR are measured on **randomly sampled pairs**, which are easier than real queries; a
deployment would look worse. 1:N thresholds also need to be much stricter than 1:1 ones
because N comparisons give N chances for a false match.

## Notebooks

```powershell
uv pip install --python .venv\Scripts\python.exe jupyterlab ipykernel
.venv\Scripts\python -m ipykernel install --user --name faceauth --display-name "Python (faceauth)"
.venv\Scripts\jupyter lab
```

| Notebook | Purpose |
|---|---|
| `notebooks/01_pipeline_walkthrough.ipynb` | one photo through detect → align → encode → compare |
| `notebooks/02_results_and_figures.ipynb` | reads `runs*/` and draws the paper figures (ROC, curves, histograms) |
| `notebooks/03_demo.ipynb` | enroll 3 people, verify 1:1, identify 1:N (calls `auth.py`) |

Training is **not** done in notebooks — use `Scripts/train.py`. The notebooks only read
results, so every number stays reproducible from the commands above. Notebook 01 has its
outputs stripped (they contained VGGFace2 photos); re-run it to regenerate them.

## Documentation and figures

| File | Content |
|---|---|
| [`Scripts/README.md`](Scripts/README.md) | every script and every function explained |
| [`docs/pipeline.md`](docs/pipeline.md) | Mermaid diagrams: data flow, enroll/verify, 1:N, training vs inference |
| [`docs/model_summary.txt`](docs/model_summary.txt) | per-layer table (108 modules) with shapes and parameters |
| [`paper/figures/architecture.png`](paper/figures/architecture.png) | encoder + training/inference branches (300 dpi) |

Regenerate the figure and the layer table:

```powershell
.venv\Scripts\python Scripts\make_figures.py
```

## Limitations

- **No liveness / anti-spoofing.** A printed photo or a screen replay of an enrolled person
  would be accepted. The system authenticates images, not living people.
- **Demographics: gender only.** VGGFace2 labels nothing else, so age, pose and skin tone are
  unmeasured. The measured male/female gap (TAR 84.7% vs 80.8%, FAR 1.25% vs 2.02%) shows the
  system is not uniform.
- **Scale.** All 8,631 identities were used, but only 50 images each (426,550 of the 3.14M
  available). Training loss still reached ~3.9 while validation AUC plateaued at the end of
  the schedule, so more images per identity — not more identities — is the next lever.
- **One global threshold** for all users and conditions.
- **Dataset noise.** VGGFace2 contains label noise, which slightly inflates the error rates.
- Not a production biometric system.

## Memory and runtime knobs

Measured on the RTX 3060 / 16 GB setup:

| Stage | Time | Notes |
|---|---|---|
| Align 1,000 ids (50k images) | ~72 s | 690 img/s with 6 workers |
| Align 6,000 ids (300k images) | ~7.2 min | same rate |
| Train 900 ids | ~30 min | 18 epochs, 1.4 min/epoch, best at 13 |
| Train 5,900 ids | ~2.9 h | 18 epochs, 9.5 min/epoch, best at 13 |
| Train 8,531 ids | ~4.3 h | 18 epochs, 14.3 min/epoch, best at 17 |
| Evaluate 40k pairs | ~2 min | includes embedding ~60k images |

| Symptom | Change |
|---|---|
| OOM while training | `--batch-size 96` (or let the auto-halving do it) |
| Slow epochs, GPU idle | raise `train.num_workers` to 6, or add a Defender exclusion |
| Too slow to iterate | `--limit 20000 --epochs 5` |
| Bigger model | `model.arch` = `resnet18` / `resnet34` / `resnet50` in the config |

If training ever collapses (loss falls, AUC at chance), the guard will stop it; the fix used
here was margin warm-up plus a lower learning rate.

## Data and licensing

VGGFace2 is distributed for research use only and is **not** redistributed in this
repository; `Data/` and the project-brief PDF are git-ignored. No model weights are committed.
