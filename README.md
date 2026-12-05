# Face Authentication — implementation notes

Implements the three steps from the project guide on **VGGFace2**, tuned for a
16 GB RAM / RTX 3060 12 GB machine.

## Results

Two complete runs, identical test protocol: **40,000 pairs from the 500 held-out test
identities** (20k same-person, 20k different-person). The test identities were never seen
during training.

| Training identities | Images | AUC | TAR @ FAR 1% | FRR @ FAR 1% | TAR @ FAR 0.1% | Rank-1 (1:N) |
|---|---|---|---|---|---|---|
| 900 | 45,000 | 0.9462 | 63.65% | 36.35% | 40.65% | 95.5% |
| **5,900** | **295,000** | **0.9718** | **83.11%** | **16.89%** | **72.10%** | **98.5%** |

- Operating thresholds: `0.3293` (900 ids) and `0.2785` (5,900 ids), both chosen for FAR 1%.
- Scaling identities 6.5× raises TAR by 19.5 points and halves FRR.
- The gender gap in TAR narrows from 6.8 to 3.8 points; the FAR disparity persists
  (female 2.02% vs male 1.25% at one global threshold).
- Checkpoints are **not** in this repository (~130 MB each). Enroll/verify needs one;
  open an issue or build it with `Scripts/train.py`.

```
Scripts/
  face_align.py             alignment module (5-point similarity transform, 112x112)
  preprocess_vggface2.py    Step 1: raw VGGFace2 -> aligned crops (resumable, parallel)
  make_pairs.py             Step 1: positive/negative pairs files
  index_dataset.py          scan aligned crops -> index CSV (label,path)
  model.py                  ResNet-18/34/50 for 112x112, ArcFace-style stem
  arcface.py                ArcFace loss (m=0.5, s=64), angle math in fp32
  dataset.py                lazy JPEG decode, hflip only
  train.py                  Step 2: AMP + SGD + warmup/cosine, margin warm-up, guards
  eval_pairs.py             ROC / FAR / FRR / TAR, threshold selection
  auth.py                   Step 3: detect (YuNet) -> align -> enroll / verify / identify
  eval_demographics.py      gender breakdown with Wilson confidence intervals
  eval_identification.py    closed-set 1:N rank-1 / rank-5
  make_figures.py           architecture figure + per-layer model table
  config.json               900-identity run (paths, hyper-parameters, threshold)
  config6k.json             5,900-identity run (separate embedding space)
  README.md                 every script and every function explained
```

## Moment 0 — environment (already done)

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe opencv-python-headless numpy tqdm
```

## Step 1 — data

```powershell
# 1. metadata (once)
tar -xzf Data\VGG-Face2\meta\bb_landmark.tar.gz -C Data\VGG-Face2\meta

# 2. images (once, ~37 GB, 3.3M files; 30-90 min)
New-Item -ItemType Directory -Force Data\VGG-Face2\raw | Out-Null
tar -xzf Data\VGG-Face2\data\vggface2_train.tar.gz -C Data\VGG-Face2\raw
tar -xzf Data\VGG-Face2\data\vggface2_test.tar.gz  -C Data\VGG-Face2\raw

# 3. verify the landmark order on 40 images (1=left eye ... 5=right mouth)
.venv\Scripts\python Scripts\preprocess_vggface2.py --root Data\VGG-Face2\raw\train `
  --landmarks Data\VGG-Face2\meta\bb_landmark\loose_landmark_train.csv `
  --out Data\aligned --draw-check 40

# 4. align 1000 identities x 50 images, holding out 100 identities for validation
.venv\Scripts\python Scripts\preprocess_vggface2.py --root Data\VGG-Face2\raw\train `
  --landmarks Data\VGG-Face2\meta\bb_landmark\loose_landmark_train.csv `
  --bbox Data\VGG-Face2\meta\bb_landmark\loose_bb_train.csv `
  --list Data\VGG-Face2\data\train_list.txt `
  --out Data\aligned --split-name train `
  --subset-ids 1000 --max-per-id 50 --val-ids 100 --workers 6

# 5. the whole test set (500 identities), for a trustworthy FAR
.venv\Scripts\python Scripts\preprocess_vggface2.py --root Data\VGG-Face2\raw\test `
  --landmarks Data\VGG-Face2\meta\bb_landmark\loose_landmark_test.csv `
  --bbox Data\VGG-Face2\meta\bb_landmark\loose_bb_test.csv `
  --out Data\aligned --split-name test --workers 6

# 6. index + pairs
.venv\Scripts\python Scripts\index_dataset.py
.venv\Scripts\python Scripts\make_pairs.py --aligned Data\aligned\val  --out Data\pairs_val.txt
.venv\Scripts\python Scripts\make_pairs.py --aligned Data\aligned\test --out Data\pairs_test.txt
```

Check `Data\aligned\_check\grid_train_guides.jpg`: eyes should sit on the yellow line.

## Step 2 — training

```powershell
# always start with the memory probe (~30 batches, prints peak VRAM + ETA)
.venv\Scripts\python Scripts\train.py --smoke

# real run
.venv\Scripts\python Scripts\train.py --epochs 20
# resume after a crash
.venv\Scripts\python Scripts\train.py --resume
```

Outputs in `runs/`: `last.pt`, `best.pt`, `log.csv`.

Safety and training behaviour:

- AMP on, loss in fp32; SGD 0.9, wd 5e-4, batch 128.
- Learning rate: **0.04** for 900 identities, **0.03** for 5,900 (halved because the class
  count, and therefore the steps per epoch, grows 6.5×).
- **Margin warm-up**: the ArcFace margin ramps 0.17 → 0.33 → 0.5 over three epochs.
  Without it, the 5,900-identity run collapsed (all embeddings identical, AUC at chance).
- **Collapse guard**: after every epoch the mean off-diagonal cosine of a fixed batch is
  printed; the run aborts if it exceeds 0.99 or if validation AUC is still at chance.
- On `CUDA out of memory` the batch size halves and the epoch restarts (down to 8).
- Checkpoints are selected on **validation AUC**, never on training loss; early stop after
  5 epochs without improvement.
- `--batch-size`, `--num-workers`, `--limit` override the config for a quick test.

## Step 3 — evaluation and demo

```powershell
# pick the threshold that gives FAR <= 0.1% on the validation pairs, store it
.venv\Scripts\python Scripts\eval_pairs.py --ckpt runs\best.pt --pairs Data\pairs_val.txt --write-threshold

# final numbers on the untouched test pairs
.venv\Scripts\python Scripts\eval_pairs.py --ckpt runs\best.pt --pairs Data\pairs_test.txt

# enroll yourself (3-5 photos), then verify
.venv\Scripts\python Scripts\auth.py enroll --name fabian --photos "C:\photos\fabian\*.jpg" --detect-check
.venv\Scripts\python Scripts\auth.py verify --name fabian --photo C:\photos\fabian\test.jpg
.venv\Scripts\python Scripts\auth.py identify --photo C:\photos\fabian\test.jpg
```

The YuNet detector (345 KB) is needed for Step 3:

```powershell
Invoke-WebRequest -Uri https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx -OutFile Scripts\models\face_detection_yunet_2023mar.onnx
```

## Notebooks (analysis, figures, demo)

```powershell
uv pip install --python .venv\Scripts\python.exe jupyterlab ipykernel matplotlib
.venv\Scripts\python -m ipykernel install --user --name faceauth --display-name "Python (faceauth)"
.venv\Scripts\jupyter lab
```

| Notebook | Purpose |
|---|---|
| `notebooks\01_pipeline_walkthrough.ipynb` | one photo through detect → align → encode → compare |
| `notebooks\02_results_and_figures.ipynb` | reads `runs*/` and draws the paper tables/figures (ROC, curves, histograms) |
| `notebooks\03_demo.ipynb` | enroll 3 people, verify 1:1, identify 1:N (calls `auth.py`) |

Training is **not** done in notebooks — use `Scripts\train.py`. The notebooks only read
results, so every number stays reproducible from the commands above.

## Documentation and figures

| File | Content |
|---|---|
| [`Scripts/README.md`](Scripts/README.md) | every script and every function explained |
| [`docs/pipeline.md`](docs/pipeline.md) | Mermaid diagrams: data flow, enroll/verify, 1:N, training vs inference |
| [`docs/model_summary.txt`](docs/model_summary.txt) | per-layer table (108 modules) with shapes and parameters |
| [`paper/figures/architecture.png`](paper/figures/architecture.png) | publication figure: encoder + training/inference branches |

Regenerate the figure and the layer table with:

```powershell
.venv\Scripts\python Scripts\make_figures.py
```

## Memory knobs

| Symptom | Change |
|---|---|
| OOM while training | `--batch-size 96` (or let the auto-halving do it) |
| Slow epochs, GPU idle | raise `train.num_workers` to 6, or check Defender exclusions |
| Too slow to iterate | `--limit 20000 --epochs 5` |
| Want bigger model | `model.arch` = `resnet34` / `resnet50` in `config.json` |

Keep `Data\VGG-Face2\*.tar.gz` as a backup; the extracted tree is reproducible
from them.
