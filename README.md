# Face Authentication — VGGFace2

A complete face-verification pipeline trained **from scratch** on VGGFace2, following the
three steps of the project guide: align → encode/train → authenticate.

Everything runs on commodity hardware: one **RTX 3060 (12 GB)** and **16 GB RAM**. Training
uses ~3 GiB of VRAM, so the same code also runs inference on a laptop CPU.

## Results

Both models were evaluated on the identical protocol: **40,000 pairs from the 500 held-out
test identities** (20,000 same-person, 20,000 different-person). Those identities were never
seen during training.

| Trained on | Images | AUC | TAR @ FAR 1% | FRR @ FAR 1% | TAR @ FAR 0.1% | Rank-1 (1:N) | Threshold |
|---|---|---|---|---|---|---|---|
| 900 identities | 45,000 | 0.9462 | 63.65% | 36.35% | 40.65% | 95.5% | 0.3293 |
| **5,900 identities** | **295,000** | **0.9718** | **83.11%** | **16.89%** | **72.10%** | **98.5%** | 0.2785 |

- Scaling identities 6.5× raises TAR by 19.5 points and roughly halves FRR.
- The gender gap in TAR narrows from 6.8 to 3.8 points at the same time; the FAR disparity
  persists (female 2.02% vs male 1.25%) because there is a single global threshold.
- Rank-5 for the 5,900-identity model: 99.5%.
- Checkpoints are **not** committed (~130 MB each, above GitHub's per-file limit). Any
  number above can be regenerated with the commands below.

## What the pipeline does

1. **Preprocess** — detect/crop every face to a 112×112 crop using a 5-point similarity
   transform onto the ArcFace reference template; fall back to the bounding box when the
   landmarks are unusable; log every fallback.
2. **Train** — ResNet-34 (34.13M parameters, stride-1 stem) with ArcFace loss
   (`m=0.5`, `s=64`), SGD, AMP, margin warm-up, early stopping on validation AUC.
3. **Authenticate** — YuNet detects the face, the *same* alignment module crops it, the
   encoder produces a 512-d embedding, and cosine similarity against the enrolled vector
   decides ACCEPT/REJECT.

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
  README.md                 every script and every function explained
docs/                       pipeline diagrams (Mermaid), model summary
notebooks/                  walkthrough, results/figures, demo
paper/figures/              architecture figure (300 dpi)
runs/, runs6k/              metrics per run (log.csv, eval_*.json) - no weights
```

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
uv pip install --python .venv\Scripts\python.exe opencv-python-headless numpy tqdm matplotlib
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

Then align the training subset. The headline model used 6,000 identities (100 held out for
validation); use `--subset-ids 1000` and `--out Data\aligned` for the smaller baseline.

```powershell
# 5,900 train + 100 validation identities, 50 images each (~7 min)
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
For the 900-identity baseline omit `--config` (it defaults to `config.json`).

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
.venv\Scripts\python Scripts\eval_pairs.py --config Scripts\config6k.json `
  --ckpt runs6k\best.pt --pairs Data\pairs_test_big.txt `
  --far 0.01 0.001 --save-scores --write-threshold

# gender breakdown at the chosen threshold
.venv\Scripts\python Scripts\eval_demographics.py --config Scripts\config6k.json `
  --ckpt runs6k\best.pt --pairs Data\pairs_test_big.txt

# closed-set 1:N over 200 identities (gallery: 4 photos each)
.venv\Scripts\python Scripts\eval_identification.py --config Scripts\config6k.json `
  --ckpt runs6k\best.pt --aligned Data\aligned --ids 200 --enroll 4
```

### 5. Step 3 — enroll, verify, identify

```powershell
# the detector (232 KB) is only needed for this step
Invoke-WebRequest -Uri https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx -OutFile Scripts\models\face_detection_yunet_2023mar.onnx

.venv\Scripts\python Scripts\auth.py --config Scripts\config6k.json --ckpt runs6k\best.pt `
  --detect-check enroll --name alice --photos "photos\alice\*.jpg"

.venv\Scripts\python Scripts\auth.py --config Scripts\config6k.json --ckpt runs6k\best.pt verify --name alice --photo "photos\alice\test.jpg"
.venv\Scripts\python Scripts\auth.py --config Scripts\config6k.json --ckpt runs6k\best.pt identify --photo "photos\alice\test.jpg"
```

`--detect-check` (a global flag, before the subcommand) saves an image with the detected
landmarks so you can verify the crop. Enroll with photos taken by the **same camera and
lighting** you will verify with — a domain change is the most common reason a live demo
scores far below the measured numbers.

## Two models, two embedding spaces

> **Do not mix them.** Embeddings from different checkpoints are incompatible.

| Run | Checkpoint | Config | Enrollments | Threshold |
|---|---|---|---|---|
| 900 identities | `runs/best.pt` | `Scripts/config.json` | `Data/enrolled/` | 0.3293 |
| 5,900 identities | `runs6k/best.pt` | `Scripts/config6k.json` | `Data/enrolled6k/` | 0.2785 |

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
- **Scale.** 5,900 of 8,631 available identities, 50 images each. Training loss reached ~3.7
  while validation AUC plateaued, so the model is data-limited rather than capacity-limited.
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
