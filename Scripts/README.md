# Scripts reference

What every file in this folder does, and what every function inside it is for.

Setup, data download and the full command sequence live in the project-level
[`README.md`](../README.md); this file is the code reference.

**Legend** — `CLI` = you run it directly; `lib` = imported by other scripts, no entry point.

**Pipeline in one line**

```
raw VGGFace2 ──► face_align ──► aligned 112x112 ──► index csv ──► ResNet-34 + ArcFace
                                                                        │
                             enroll / verify / identify ◄── best.pt ◄────┘
                                        ▲
                                        └── evaluated on sampled pairs (FAR/FRR/TAR)
```

| File | Kind | Stage | One-line role |
|---|---|---|---|
| `face_align.py` | lib | 1 | the alignment contract: 5 points → 112×112 crop |
| `preprocess_vggface2.py` | CLI | 1 | batch-aligns the whole dataset, resumably, in parallel |
| `make_pairs.py` | CLI | 1 | builds same/different-person pair lists for evaluation |
| `index_dataset.py` | CLI | 1 | turns aligned folders into `label,path` CSVs |
| `common.py` | lib | 2 | config loading, path resolution, seeds, device |
| `model.py` | lib | 2 | the ResNet encoders (18/34/50) for 112×112 |
| `arcface.py` | lib | 2 | the ArcFace loss |
| `dataset.py` | lib | 2 | lazy dataset over the index + DataLoader factory |
| `train.py` | CLI | 2 | the training loop (AMP, cosine, early stop, guards) |
| `eval_pairs.py` | CLI + lib | 3 | pairs → FAR/FRR/TAR/ROC; also the per-epoch validator |
| `auth.py` | CLI | 3 | Step 3: enroll / verify / identify |
| `eval_demographics.py` | CLI | 3 | gender breakdown of the pair metrics |
| `eval_identification.py` | CLI | 3 | closed-set 1:N rank-1/rank-5 |
| `make_figures.py` | CLI | — | generates the architecture figure and the per-layer model table |
| `publish_hf.py` | CLI | — | builds the Hugging Face bundle (encoder-only) and uploads it |
| `config.json` | data | — | 900-identity run: paths, hyper-parameters, threshold |
| `config6k.json` | data | - | 5,900-identity run (separate models are incompatible) |
| `config8k.json` | data | - | 8,531-identity run (separate models are incompatible) |
| `models/face_detection_yunet_2023mar.onnx` | data | 3 | YuNet face detector (232 KB), used only by `auth.py` |

---

## Stage 1 — data

### `face_align.py` — lib

Everything that turns "a face somewhere in a photo" into "a 112×112 crop in the same
coordinates as every training image". Reused unchanged by `auth.py`, because the guide
warns that a training/authentication alignment mismatch is a leading cause of failure.

Module constants: `SIZE = 112`, `ARCFACE_REF` (the 5 reference points).

| Function | Purpose |
|---|---|
| `to_5_points(pts)` | Accepts 5 points or 68 dlib-style points and reduces them to the 5 we need (eye means, nose tip, mouth corners) — lets you change detector without touching the rest |
| `landmarks_valid(pts5, min_eye_dist=8.0)` | Sanity checks: finite values, eyes far enough apart, eyes ordered left→right, mouth corners ordered, and eyes < nose < mouth vertically. Rejects corrupt landmarks and catches a detector that returns them mirrored |
| `align_face(img, pts5)` | Establishes a similarity transform (rotation + scale + translation, `cv2.estimateAffinePartial2D` with LMEDS) onto `ARCFACE_REF`, then warps to 112×112. Returns `None` if the transform fails |
| `crop_bbox(img, x, y, w, h)` | Fallback with no usable landmarks: square crop centred on the box, resized with `INTER_AREA` |

### `preprocess_vggface2.py` — CLI

The batch step from the guide: resumable, parallel, logs every skip or fallback.

| Function | Purpose |
|---|---|
| `ensure_dir(path)` | Per-worker cache of created folders; avoids one `makedirs` syscall per image (3.3M of them) |
| `strip_ext(name)` | Drops the extension so filenames match the CSV keys (`n000002/0001_01`) |
| `load_csv(path)` | Landmark or bbox CSV → `{image_name: np.array}`, skipping the header |
| `read_list(path)` | Reads `train_list.txt` / `test_list.txt` |
| `work(task)` | One image, in a worker: skip if the destination exists → `imread` → `align_face` → else `crop_bbox` → else `skipped`; writes atomically (`.tmp` then `os.replace`) so an interruption never leaves half files |
| `draw_check(rels, lms, root, out_dir, n, rng)` | Draws landmarks 1–5 on N random images — the visual gate that verifies the CSV point order before trusting it |
| `make_grid(paths, out_file, cols=8, guides=False)` | Contact sheet of aligned crops; `guides=True` draws the reference eye-height line |
| `tasks()` | Generator yielding `(source, destination, landmarks, bbox)` to the pool |
| `main()` | CLI: loads CSVs, builds the image list (from `--list` or by scanning `--root`), filters identities by `--min-imgs`, samples `--subset-ids`, caps `--max-per-id`, holds out `--val-ids` identities (persisted in `val_identities.txt`), runs `Pool`, tallies statuses, writes `preprocess_log_<split>.csv` and the grids |

### `make_pairs.py` — CLI

Builds the verification test/validation sets. Not used for training.

| Function | Purpose |
|---|---|
| `main()` | Scans identity folders; emits half positive pairs (two *different* photos of one identity) and half negative pairs (two different identities); deduplicates positives; shuffles; writes `path_a path_b label` (1 = same person, 0 = different) |

### `index_dataset.py` — CLI

| Function | Purpose |
|---|---|
| `index_split(split_dir, out_dir, split, exts)` | Walks identity folders in sorted order, assigns one integer label per identity, streams `label,path` rows (paths relative to the aligned root) and writes `<split>_labels.json` |
| `main()` | Runs it for `train` / `val` / `test`, skipping folders that do not exist |

---

## Stage 2 — encoder and training

### `common.py` — lib

| Function | Purpose |
|---|---|
| `load_config(path=None)` | Reads the JSON and resolves `paths` relative to the project root into `Path` objects |
| `save_config(cfg, path=None)` | Writes the config back, converting paths to project-relative form so the file stays portable (a laptop copy must work) |
| `set_seed(seed=42)` | Seeds `random`, numpy and torch |
| `pick_device(prefer="cuda")` | CUDA when available, otherwise CPU — this is what lets the demo run on the i3 laptop |

### `model.py` — lib

ArcFace-style ResNet: stride-1 stem, four stages that each begin with stride 2, so
112×112 ends at 7×7 and the head flattens 512·7·7.

| Function / class | Purpose |
|---|---|
| `conv3x3(in_c, out_c, stride)` | 3×3 convolution without bias (BatchNorm follows) |
| `BasicBlock` | Two 3×3 convs (BN→Conv→PReLU) plus an identity or 1×1 projection shortcut — ResNet-18/34 |
| `Bottleneck` | 1×1 → 3×3 → 1×1 with expansion 4 — ResNet-50 |
| `ResNetFace` | Stem (3×3, stride 1, BN, PReLU), the four stages, then BN → Dropout → Flatten → Linear → BN. `forward()` returns the **raw** embedding; callers L2-normalise |
| `ResNetFace._make_stage(block, in_c, width, n, stride)` | Builds `n` blocks, the first one carrying the stride |
| `build_model(arch, embedding_size, dropout, size)` | Factory used everywhere; `arch` is `resnet18`, `resnet34` or `resnet50` |

### `arcface.py` — lib

| Function / class | Purpose |
|---|---|
| `ArcFace(embedding_size, num_classes, s=64.0, m=0.5)` | Learnable class-centre matrix `[C, D]` |
| `ArcFace.forward(embeddings, labels)` | L2-normalises embeddings *and* centres; `θ = acos(cos)`; replaces the target logit with `cos(θ + m)`; returns cross-entropy of `s · logits`. The angle arithmetic runs in float32 even under AMP |

### `dataset.py` — lib

| Function / class | Purpose |
|---|---|
| `read_index(index_csv)` | `label,path` rows → list of tuples |
| `_to_tensor(img_bgr, size, mean, std)` | BGR→RGB, `(x − 127.5) / 128`, HWC→CHW |
| `AlignedFaces` | Dataset over an index CSV; `limit` subsamples for quick runs; horizontal flip only when `train=True` (the guide warns against heavy augmentation) |
| `worker_init` | Sets `cv2.setNumThreads(0)` inside DataLoader workers to avoid thread oversubscription |
| `make_loader(...)` | DataLoader with `pin_memory`, persistent workers, prefetch 2, seeded shuffle |

### `train.py` — CLI

| Function | Purpose |
|---|---|
| `lr_factor(epoch, warmup, total)` | Linear warm-up, then cosine decay to zero |
| `save_ckpt(path, model, head, ...)` | Saves **model + ArcFace head + metadata**; the head matters, otherwise `--resume` silently restarts the classifier |
| `main()` | The whole loop: config/CLI overrides, datasets, class count, model + ArcFace, SGD, `LambdaLR`, `GradScaler`; optional resume (restores model *and* head, fast-forwards the scheduler); a fixed probe batch for the diversity check; per-epoch: AMP forward, gradient accumulation, clipping, **OOM auto-halving with epoch restart**, validation on the val pairs, **margin warm-up** (`head.m` ramps 0 → 0.5), `last.pt` every epoch and `best.pt` on the best AUC, CSV log, **collapse guard** (aborts if the mean embedding cosine > 0.99 or AUC is still at chance after 2 epochs), early stop on patience |

---

## Stage 3 — evaluation and authentication

### `eval_pairs.py` — CLI + lib

The single implementation of the metrics. `train.py` calls it every epoch, and the
demographics/identification scripts reuse its helpers, so training, the paper and the
demos cannot disagree.

| Function / class | Purpose |
|---|---|
| `_ImageList` | Label-free dataset over arbitrary image paths (evaluation needs no class ids) |
| `read_pairs(path)` | Parses `path_a path_b label` |
| `_resolve(raw, cfg)` | Accepts absolute, project-relative (`Data/aligned/...`) or aligned-relative (`val/n001/0001.jpg`) paths |
| `embed_paths(model, paths, cfg, device, batch_size, workers)` | Batched `no_grad` (and AMP on CUDA) embedding → L2-normalised numpy array |
| `pair_scores(embeddings, paths, pairs)` | Cosine similarity per pair, split into positives and negatives |
| `roc_sweep(pos, neg, grid=4001)` | Sweeps thresholds (score quantiles) → FAR and TAR arrays, vectorised with `searchsorted` |
| `_auc(pos, neg)` | Mann–Whitney AUC with correct handling of tied scores |
| `compute_metrics(pos, neg, far_targets)` | Best accuracy and its threshold; for each target FAR: threshold, actual FAR, TAR, FRR; plus means and counts |
| `load_model_from_ckpt(path, device)` | Rebuilds the architecture from the checkpoint metadata and loads the weights |
| `evaluate_pairs(..., return_scores=False)` | The whole pipeline in one call (resolve → embed → score → metrics); used by training and by the demographics script |
| `main()` | CLI: prints the table, writes `eval_<pairs>.json`, `--save-scores` writes the raw scores for ROC plots, `--write-threshold` stores the operating threshold in the config |

### `auth.py` — CLI

Step 3 of the guide. Uses the **same** `face_align.align_face`, so a photo is preprocessed
exactly like the training data.

| Function | Purpose |
|---|---|
| `load_detector(cfg)` | Creates the YuNet detector; if the ONNX is missing it prints the download command instead of crashing obscurely |
| `detect_largest(img, detector)` | Detects faces, keeps the largest box, and **sorts eyes and mouth corners by x** so the output matches the template order whatever convention the detector uses |
| `align_from_photo(img, detector, cfg)` | detect → `landmarks_valid` → `align_face`, with bbox fallback; returns `(crop, points)` |
| `to_tensor(face_bgr, cfg)` | Crop → normalised `1×3×112×112` tensor |
| `embed_batch(model, faces, cfg, device)` | Batched forward under autocast → L2-normalised numpy |
| `load_encoder(ckpt, cfg, device)` | Inference-only model loader |
| `annotate(img, pts, path)` | Saves an image with numbered landmarks (used by `--detect-check`) |
| `cmd_enroll(args, ...)` | Globs the photos, aligns and embeds each, **averages** them, re-normalises and saves `Data/enrolled*/<name>.npz`. Skips (and counts) photos with no detectable face |
| `_threshold(args, cfg, stored=None)` | Resolution order: CLI flag > value stored in the `.npz` > `config.json` |
| `cmd_verify(args, ...)` | Embeds one photo, cosine against the stored vector, prints similarity, threshold and ACCEPT/REJECT |
| `cmd_identify(args, ...)` | Compares against every enrolled `.npz`, prints the top-5 with per-candidate verdicts |
| `main()` | Subcommand CLI: `enroll`, `verify`, `identify` |

### `eval_demographics.py` — CLI

| Function | Purpose |
|---|---|
| `load_gender(path)` | Parses `identity_meta.csv` into `identity → m/f`; survives the `" Gender"` header spacing, BOM and stray extra fields |
| `identity_of(path)` | Identity name = the parent folder name |
| `wilson(k, n, z=1.96)` | 95% Wilson confidence interval for a proportion (honest error bars on small groups) |
| `metrics(mask_pos, mask_neg)` | FAR/TAR/FRR/AUC for one group at a fixed threshold, with CIs |
| `main()` | Embeds each image once, splits the pairs by gender (positives within a gender; negatives only same-gender, so groups are compared fairly; cross-gender negatives reported separately), prints the table and writes `eval_demographics.json` |

### `eval_identification.py` — CLI

| Function | Purpose |
|---|---|
| `main()` | Builds a gallery (mean embedding of N photos per identity) plus one held-out probe each, ranks by cosine and reports rank-1 / rank-5 accuracy and how many probes pass the threshold. `--aligned` points at the folder holding the crops referenced by the index |

---

### `make_figures.py` — CLI (documentation helper)

Not part of training or evaluation; it only documents the model.

| Function | Purpose |
|---|---|
| `architecture_figure(path)` | Draws the encoder + training/inference schematic. It runs a real forward pass first and asserts the output is `(1, 512)`, so the figure cannot show stale shapes |
| `_layer_rows(model, size)` | One forward pass with hooks on every leaf module, capturing call order, output shape and each module's own parameter count |
| `_shape(shape)` / `_fmt_params(n)` | Small formatting helpers for the table |
| `model_summary(path)` | Writes `docs/model_summary.txt`: a stage summary plus the 108-module layer table with totals |
| `main()` | Generates `paper/figures/architecture.png` and `docs/model_summary.txt` |

```powershell
.venv\Scripts\python Scripts\make_figures.py
```

Outputs: `paper/figures/architecture.png` (300 dpi) and `docs/model_summary.txt`.

### `publish_hf.py` — CLI (release helper)

| Function | Purpose |
|---|---|
| `build_bundle()` | Strips the ArcFace head from `runs8k/best.pt` (the classifier is training scaffolding), copies `model.py`, `config8k.json`, the figure and the layer table, and **generates the model card from the measured JSONs** so the Hub numbers cannot drift |
| `upload()` | Resolves the account from the token, creates the model repo and uploads `hf_model/` |
| `main()` | `--build-only` inspects the bundle without publishing; the default builds and uploads |

```powershell
.venv\Scripts\python Scripts\publish_hf.py --build-only
.venv\Scripts\hf.exe auth login          # once, stores the token outside the repo
.venv\Scripts\python Scripts\publish_hf.py
```

Outputs: `hf_model/` (git-ignored) and the public model at
<https://huggingface.co/RzRz-Dev/vggface2-arcface-resnet34>.

## How the modules depend on each other

```
common ─────────────────────────────► every script
face_align ──► preprocess_vggface2
           └─► auth                (same alignment, both sides of the pipeline)

model ──► train, eval_pairs, auth
arcface ──► train
dataset ──► train

eval_pairs ──► train              (per-epoch validation)
           ├─► eval_demographics
           └─► eval_identification
```

## Short command reference

```powershell
# Stage 1
python Scripts\preprocess_vggface2.py --root Data\VGG-Face2\raw\train `
  --landmarks Data\VGG-Face2\meta\bb_landmark\loose_landmark_train.csv `
  --bbox Data\VGG-Face2\meta\bb_landmark\loose_bb_train.csv `
  --list Data\VGG-Face2\data\train_list.txt `
  --out Data\aligned6k --split-name train `
  --subset-ids 6000 --max-per-id 50 --val-ids 100 --workers 6

python Scripts\index_dataset.py --aligned Data\aligned6k --out Data\index6k
python Scripts\make_pairs.py --aligned Data\aligned6k\val --out Data\pairs_val_6k.txt

# Stage 2
python Scripts\train.py --config Scripts\config6k.json --smoke
python Scripts\train.py --config Scripts\config6k.json --epochs 20

# Stage 3
python Scripts\eval_pairs.py --config Scripts\config6k.json --ckpt runs6k\best.pt `
  --pairs Data\pairs_test_big.txt --far 0.01 0.001 --write-threshold --save-scores
python Scripts\eval_demographics.py --config Scripts\config6k.json --ckpt runs6k\best.pt
python Scripts\eval_identification.py --config Scripts\config6k.json --ckpt runs6k\best.pt `
  --aligned Data\aligned --ids 200 --enroll 4
python Scripts\auth.py --config Scripts\config6k.json --ckpt runs6k\best.pt enroll `
  --name alice --photos "photos\alice\*.jpg"
python Scripts\auth.py --config Scripts\config6k.json --ckpt runs6k\best.pt verify `
  --name alice --photo "photos\alice\test.jpg"
```

> Two models exist in this project (`runs\` = 900 identities, `runs6k\` = 5,900).
> Their embedding spaces are **incompatible**: always pass the matching `--config`
> and `--ckpt`, and never enroll with one and verify with the other.
> Enrollment folders are therefore separate: `Data\enrolled\` and `Data\enrolled6k\`.
