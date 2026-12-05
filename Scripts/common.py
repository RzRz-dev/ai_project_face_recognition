"""Small shared helpers: config loading, seeding, device pick.

Paths in Scripts/config.json are relative to the project root (the parent of
this Scripts folder); they are resolved to absolute Path objects on load.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "Scripts" / "config.json"


def load_config(path=None):
    p = Path(path) if path else DEFAULT_CONFIG
    if not p.exists():
        raise SystemExit(f"config not found: {p}")
    cfg = json.loads(p.read_text(encoding="utf-8"))
    for key, value in list(cfg.get("paths", {}).items()):
        v = Path(value)
        cfg["paths"][key] = v if v.is_absolute() else (ROOT / v)
    return cfg


def save_config(cfg, path=None):
    """Write the config back (used to store the chosen threshold).

    Paths are stored relative to the project root so the config stays portable
    (e.g. when the project is copied to the demo laptop).
    """
    p = Path(path) if path else DEFAULT_CONFIG
    out = json.loads(json.dumps(cfg, default=str))
    for key, value in out.get("paths", {}).items():
        try:
            out["paths"][key] = Path(value).relative_to(ROOT).as_posix()
        except ValueError:
            pass  # absolute path outside the project: keep as is
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(prefer="cuda"):
    if prefer == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"
