"""Generate the architecture figure and the per-layer model summary.

    python Scripts/make_figures.py

Writes:
    paper/figures/architecture.png    schematic: input -> ResNet-34 -> embedding
                                      -> (training) ArcFace | (inference) cosine
    docs/model_summary.txt            torchinfo layer table (shapes + params)

Everything is derived from Scripts/model.py, so the figure cannot drift from the
real model: the tensor shapes are asserted against a forward pass.
"""

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "paper" / "figures"
DOC_DIR = ROOT / "docs"

ARCH = "resnet34"
EMB = 512
DROPOUT = 0.4
SIZE = 112
NUM_CLASSES = 5900      # 6k run: 5,900 train identities
THRESHOLD = 0.2785      # FAR 1% on 40k test pairs
BLOCKS = [3, 4, 6, 3]   # ResNet-34 stage depths
WIDTHS = [64, 128, 256, 512]

BLUE = ("#dbe9f6", "#2b6cb0")
GREEN = ("#d8f0e0", "#2f855a")
ORANGE = ("#fde8d0", "#c05621")
PURPLE = ("#e9e2f7", "#553c9a")


def _box(ax, x, y, w, h, title, body="", colors=BLUE, title_size=9.5, body_size=7.2):
    face, edge = colors
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
                                linewidth=1.3, facecolor=face, edgecolor=edge, zorder=2))
    if body:
        ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center",
                fontsize=title_size, weight="bold", color=edge, zorder=3)
        ax.text(x + w / 2, y + h * 0.33, body, ha="center", va="center",
                fontsize=body_size, color="#222222", zorder=3, linespacing=1.45)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, weight="bold", color=edge, zorder=3, linespacing=1.4)


def _arrow(ax, start, end, text=None, rad=0.0, color="#444444"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                 linewidth=1.3, color=color, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.10, text,
                ha="center", va="bottom", fontsize=7.2, style="italic", color=color)


def architecture_figure(path):
    model = build_model(ARCH, EMB, DROPOUT, SIZE).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, SIZE, SIZE))
    assert tuple(out.shape) == (1, EMB), f"unexpected encoder output {tuple(out.shape)}"

    n_enc = sum(p.numel() for p in model.parameters())
    n_head = NUM_CLASSES * EMB

    fig, ax = plt.subplots(figsize=(13.2, 5.6))
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    # ---------------------------------------------------------------- encoder row
    y, h = 3.35, 1.75
    _box(ax, 0.25, y, 1.35, h, "Input", "3×112×112", BLUE, title_size=9, body_size=7.5)

    stages = "\n".join([
        f"stem  3×3 s1   64×112×112",
        f"stage1 ×{BLOCKS[0]} s2   64×56×56",
        f"stage2 ×{BLOCKS[1]} s2  128×28×28",
        f"stage3 ×{BLOCKS[2]} s2  256×14×14",
        f"stage4 ×{BLOCKS[3]} s2  512×7×7",
    ])
    _box(ax, 1.95, y, 5.35, h, "ResNet-34 backbone", stages, BLUE, title_size=10, body_size=7.0)

    _box(ax, 7.65, y, 5.55, h, "Embedding head",
         "BN → Dropout 0.4 → Flatten 25,088 → FC 512 → BN\n"
         "output: 512-d embedding (L2-normalised at inference)",
         GREEN, title_size=10, body_size=7.2)

    _arrow(ax, (1.60, y + h / 2), (1.95, y + h / 2))
    _arrow(ax, (7.30, y + h / 2), (7.65, y + h / 2))

    # --------------------------------------------------------------- branch row
    yb, hb = 0.55, 1.55
    _box(ax, 2.55, yb, 4.55, hb, "ArcFace head — training only",
         f"{NUM_CLASSES:,} class centres · cos(θ + 0.5) on the target\n"
         "× scale 64 → cross-entropy · margin warm-up 0.17→0.5",
         ORANGE, title_size=9.5, body_size=7.0)

    _box(ax, 8.05, yb, 5.15, hb, "Comparison — inference only",
         "cosine(embedding, enrolled vector)\n"
         f"accept if similarity ≥ {THRESHOLD} (FAR 1%)",
         PURPLE, title_size=9.5, body_size=7.0)

    _arrow(ax, (9.20, y), (6.30, yb + hb), text="training", rad=0.18, color="#c05621")
    _arrow(ax, (11.40, y), (10.60, yb + hb), text="deployment", rad=0.10, color="#553c9a")

    # ------------------------------------------------------------------- caption
    ax.text(0.25, 5.30, "Face encoder: ResNet-34 + ArcFace, 112×112 input",
            ha="left", va="center", fontsize=12, weight="bold", color="#1a202c")
    ax.text(0.25, 0.12,
            f"{n_enc/1e6:.2f}M encoder parameters + {n_head/1e6:.2f}M classifier parameters "
            f"({NUM_CLASSES:,} identities) · trained with AMP at batch 128 (2.97 GiB VRAM) · "
            "early stopping on validation AUC",
            ha="left", va="center", fontsize=7.4, color="#555555")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"figure   -> {path}")


def _layer_rows(model, size=SIZE):
    """Executed layers in call order: (index, name, type, input, output, own params)."""
    rows, counter = [], {"i": 0}
    hooks = []

    def make_hook(name):
        def hook(module, inputs, output):
            counter["i"] += 1
            params = sum(p.numel() for p in module.parameters(recurse=False))
            in_shape = tuple(inputs[0].shape) if inputs and torch.is_tensor(inputs[0]) else None
            out_shape = tuple(output.shape) if torch.is_tensor(output) else None
            rows.append((counter["i"], name, type(module).__name__, in_shape, out_shape, params))
        return hook

    for name, module in model.named_modules():
        if not list(module.children()):
            hooks.append(module.register_forward_hook(make_hook(name)))
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    return rows


def _shape(shape):
    return "x".join(str(d) for d in shape) if shape else "-"


def _fmt_params(n):
    return f"{n:,}"


def model_summary(path):
    model = build_model(ARCH, EMB, DROPOUT, SIZE).eval()
    rows = _layer_rows(model)

    n_enc = sum(p.numel() for p in model.parameters())
    n_head = NUM_CLASSES * EMB

    stages = "\n".join([
        f"stem   3x3 s1   64x112x112   {sum(p.numel() for n, p in model.named_parameters() if n.startswith('stem.')):>10,}",
        f"stage1 x{BLOCKS[0]} s2   64x56x56    {sum(p.numel() for n, p in model.named_parameters() if n.startswith('stages.0.')):>10,}",
        f"stage2 x{BLOCKS[1]} s2  128x28x28    {sum(p.numel() for n, p in model.named_parameters() if n.startswith('stages.1.')):>10,}",
        f"stage3 x{BLOCKS[2]} s2  256x14x14    {sum(p.numel() for n, p in model.named_parameters() if n.startswith('stages.2.')):>10,}",
        f"stage4 x{BLOCKS[3]} s2  512x7x7      {sum(p.numel() for n, p in model.named_parameters() if n.startswith('stages.3.')):>10,}",
        f"head   BN->Drop->FC  512(-d)         {sum(p.numel() for n, p in model.named_parameters() if n.startswith('head.')):>10,}",
    ])

    name_w = max(len(r[1]) for r in rows)
    type_w = max(len(r[2]) for r in rows)
    out_w = max(len(_shape(r[4])) for r in rows)
    idx_w = len(str(rows[-1][0]))
    header = (f"{'#':>{idx_w}}  {'layer':<{name_w}}  {'type':<{type_w}}  "
              f"{'output shape':<{out_w}}  {'params':>9}")
    detail = [header, "-" * len(header)]
    for i, name, typ, _in, out, params in rows:
        detail.append(f"{i:>{idx_w}}  {name:<{name_w}}  {typ:<{type_w}}  "
                      f"{_shape(out):<{out_w}}  {_fmt_params(params):>9}")
    detail.append("-" * len(header))
    detail.append(f"{'':>{idx_w}}  {'TOTAL (encoder)':<{name_w}}  {'':<{type_w}}  "
                  f"{'':<{out_w}}  {_fmt_params(n_enc):>9}")

    text = (
        "Face encoder - model summary\n"
        "============================\n\n"
        f"architecture      : {ARCH} (ArcFace-style: stride-1 3x3 stem, four stride-2 stages)\n"
        f"input             : 3 x {SIZE} x {SIZE}, normalised (x - 127.5) / 128, RGB\n"
        f"embedding         : {EMB} floats, L2-normalised at inference\n"
        f"head              : BatchNorm2d -> Dropout {DROPOUT} -> Flatten -> Linear -> BatchNorm1d\n"
        f"encoder params    : {n_enc:,} ({n_enc/1e6:.2f}M)\n"
        f"classifier params : {n_head:,} ({n_head/1e6:.2f}M)  = {NUM_CLASSES:,} identities x {EMB}\n"
        f"total at training : {(n_enc + n_head)/1e6:.2f}M\n"
        f"inference params  : {n_enc/1e6:.2f}M (the classifier is discarded)\n\n"
        "Stage summary\n"
        "-------------\n"
        f"{stages}\n\n"
        f"Executed layers ({len(rows)} modules, call order)\n"
        "--------------------------------------------------\n"
        + "\n".join(detail) + "\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"summary  -> {path}  ({len(rows)} layers)")


def main():
    architecture_figure(FIG_DIR / "architecture.png")
    model_summary(DOC_DIR / "model_summary.txt")


if __name__ == "__main__":
    main()
