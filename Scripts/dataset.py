"""Dataset over the aligned 112x112 crops.

The dataset is described by an index CSV written by index_dataset.py:

    label,path
    0,train/n000002/0001_01.jpg

Only the index is kept in memory (not the images); JPEGs are decoded lazily in
the DataLoader workers. No heavy augmentation: the PDF advises against it.
"""

import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def read_index(index_csv):
    rows = []
    with open(index_csv, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for label, rel in reader:
            rows.append((int(label), rel))
    return rows


def _to_tensor(img_bgr, size, mean, std):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    img = (img - mean) / std
    return torch.from_numpy(np.ascontiguousarray(np.transpose(img, (2, 0, 1))))


class AlignedFaces(Dataset):
    def __init__(self, index_csv, aligned_root, size=112, mean=127.5, std=128.0,
                 train=False, limit=0, seed=42):
        self.rows = read_index(index_csv)
        if limit and limit < len(self.rows):
            rng = np.random.default_rng(seed)
            keep = np.sort(rng.choice(len(self.rows), limit, replace=False))
            self.rows = [self.rows[i] for i in keep]
        if not self.rows:
            raise SystemExit(f"empty index: {index_csv}")
        self.root = Path(aligned_root)
        self.size = size
        self.mean = mean
        self.std = std
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        label, rel = self.rows[i]
        img = cv2.imread(str(self.root / rel), cv2.IMREAD_COLOR)
        if img is None:
            # never expected on aligned crops; keep shapes consistent if it happens
            img = np.zeros((self.size, self.size, 3), np.uint8)
        if self.train and np.random.rand() < 0.5:  # horizontal flip only
            img = img[:, ::-1]
        return _to_tensor(img, self.size, self.mean, self.std), label


def worker_init(_worker_id):
    cv2.setNumThreads(0)


def make_loader(dataset, batch_size, shuffle, num_workers=4, seed=0, drop_last=True):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
        worker_init_fn=worker_init if num_workers > 0 else None,
        generator=generator if shuffle else None,
    )
