"""The data: the tables, the folds, the resized copies, and the photographs as the network sees them.

Anything that touches pixels lives here and nowhere else. If training and
prediction prepared an image in two slightly different ways, the difference
would not show in the validation score and would show on the leaderboard.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

TARGET = "usability"
GREY = 128


# ------------------------------------------------------------------ tables

def train_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["data"]["raw"]) / "train.csv")


def test_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["data"]["raw"]) / "sample_submission.csv")[["image_id"]]


def assign_folds(df: pd.DataFrame, column: str, n_folds: int) -> np.ndarray:
    """A fold number per row; every unit of `column` lands whole in one fold.

    Units are dealt largest first to the fold with the fewest photographs so
    far, which keeps the folds close in size. Deterministic: the same table
    gives the same folds on every machine.
    """
    sizes = df[column].value_counts().sort_index()
    order = sorted(sizes.index, key=lambda u: (-sizes[u], u))
    load, fold_of = [0] * n_folds, {}
    for u in order:
        k = int(np.argmin(load))
        fold_of[u] = k
        load[k] += sizes[u]
    return df[column].map(fold_of).to_numpy()


# ------------------------------------------------------------------ images

def cache_path(cfg: dict, split: str, image_id: str) -> Path:
    return Path(cfg["data"]["work"]) / f"{split}_{cfg['data']['cache_size']}" / f"{image_id}.jpg"


def photo_path(cfg: dict, split: str, image_id: str) -> Path:
    """Where the network's input is read from: the original photograph when tiling, else the resized copy."""
    if cfg["data"].get("tile"):
        return Path(cfg["data"]["raw"]) / split / f"{image_id}.jpg"
    return cache_path(cfg, split, image_id)


def resize_photo(src: Path, dst: Path, size: int) -> None:
    """Long side to `size` px, aspect kept. Used for training and test photographs alike."""
    im = Image.open(src)
    im.draft("RGB", (size, size))          # decode the JPEG at 1/2 or 1/4 scale when that is enough
    im = im.convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=95)


def letterbox(path: Path, size: int, scale: float = 1.0) -> np.ndarray:
    """The photograph as grey uint8 (size, size): long side scaled to `size * scale`, centred on mid-grey.

    Area averaging when shrinking, so that fine blur survives the resize as
    well as it can; that blur is what the label is mostly about. Grey, as in
    labs 3 and 4: the cache keeps the colour for whoever needs it. A `scale`
    below 1 (augmentation) shrinks the photograph within the same single
    resize, so it adds no second interpolation.
    """
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h, w = im.shape
    s = size * scale / max(h, w)
    if s != 1.0:
        im = cv2.resize(im, (round(w * s), round(h * s)),
                        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        h, w = im.shape
    out = np.full((size, size), GREY, np.uint8)
    top, left = (size - h) // 2, (size - w) // 2
    out[top:top + h, left:left + w] = im
    return out


def tile_starts(length: int, tile: int, n: int) -> list[int]:
    """`n` tile positions spread evenly from one edge to the other, so that they cover all of `length`."""
    if n * tile < length:
        raise ValueError(f"{n} tiles of {tile} px cannot cover {length} px")
    if n == 1:
        return [(length - tile) // 2]
    return [round(i * (length - tile) / (n - 1)) for i in range(n)]


def tiles(path: Path, tile: int, grid: tuple[int, int], mirror: bool = False) -> np.ndarray:
    """The photograph at its own resolution, as grey uint8 tiles (n, tile, tile) that cover all of it.

    No resize at all: the letters are seen with every pixel the camera
    recorded, and no padding around the page, so the shape of a letterbox
    border can no longer tell the network which camera (and so which
    photographer) took it. `grid` is the number of tiles along the long and
    the short side, the same for every photograph, so the number of tiles
    says nothing either; neighbouring tiles overlap where the side is shorter
    than the tiles. Nothing is cut off, so the label (the whole page's OCR
    error) stays true. A side shorter than one tile (only some downscaled
    training photographs) is padded with grey. `mirror` flips the photograph
    left-right before tiling; the tile positions are symmetric, so this gives
    exactly the tiles of the mirrored photograph.
    """
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mirror:
        im = im[:, ::-1]
    h, w = im.shape
    if h < tile or w < tile:
        H, W = max(h, tile), max(w, tile)
        out = np.full((H, W), GREY, np.uint8)
        out[(H - h) // 2:(H - h) // 2 + h, (W - w) // 2:(W - w) // 2 + w] = im
        im, h, w = out, H, W
    n_long, n_short = grid
    ny, nx = (n_long, n_short) if h >= w else (n_short, n_long)
    return np.stack([im[y:y + tile, x:x + tile]
                     for y in tile_starts(h, tile, ny) for x in tile_starts(w, tile, nx)])


class Photos(Dataset):
    """Photographs from the resize cache, letterboxed, as float tensors (1, size, size) in [0, 1].

    With `augment`, each photograph is mirrored left-right with probability
    1/2 and shifted by up to `max_shift` px (lab 4's "safe" augmentation).
    Optionally also:
      * shrunk to a random `min_scale`..1 of the square, inside the one resize
        letterbox does anyway: the page smaller in the frame, as when the
        photograph is taken from further away;
      * rotated by a random multiple of 90 degrees (`rot90`), which only moves
        pixels around: pages are photographed in every orientation.
    Nothing else: brightness, contrast and blur are what the label measures,
    so changing them would make a training example with the wrong label. For
    the same reason no rotation by other angles and no zooming in: both
    resample the pixels once more (softening them), and zooming in would cut
    off part of the page the label is about.

    With `tile`, each photograph is instead the stack of tiles of `tiles()`,
    a tensor (n, 1, tile, tile), and the only augmentation is the mirror: a
    shift would move the tiles off the edge of the page.
    """

    def __init__(self, paths, targets=None, size: int = 768, augment: bool = False,
                 max_shift: int = 16, min_scale: float = 1.0, rot90: bool = False,
                 tile: int | None = None, grid: tuple[int, int] = (3, 2)):
        if tile and (min_scale < 1.0 or rot90):
            raise ValueError("tiling supports the mirror only, not min_scale or rot90")
        self.tile, self.grid = tile, tuple(grid)
        self.paths = list(paths)
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        self.size, self.augment, self.max_shift = size, augment, max_shift
        self.min_scale, self.rot90 = min_scale, rot90

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        if self.tile:
            mirror = self.augment and np.random.rand() < 0.5
            x = tiles(self.paths[i], self.tile, self.grid, mirror)
            return torch.from_numpy(np.ascontiguousarray(x)[:, None]).float().div_(255), y
        # Random numbers are drawn only for the augmentations that are on, so a
        # config without the new ones draws exactly what the reference drew.
        scale = 1.0
        if self.augment and self.min_scale < 1.0:
            scale = np.random.uniform(self.min_scale, 1.0)
        x = letterbox(self.paths[i], self.size, scale)
        if self.augment:
            if np.random.rand() < 0.5:
                x = x[:, ::-1]
            s = self.max_shift
            if s:
                pad = np.pad(x, s, constant_values=GREY)
                dy, dx = np.random.randint(0, 2 * s + 1, size=2)
                x = pad[dy:dy + self.size, dx:dx + self.size]
            if self.rot90:
                x = np.rot90(x, np.random.randint(4))
        x = torch.from_numpy(np.ascontiguousarray(x)[None]).float().div_(255)
        return x, y


def make_photos(cfg: dict, split: str, image_ids, targets=None, augment: bool = False) -> Photos:
    """The dataset of these photographs exactly as the config prepares them, for training and prediction alike."""
    d, t = cfg["data"], cfg["train"]
    return Photos([photo_path(cfg, split, i) for i in image_ids], targets, size=d["image_size"],
                  augment=augment, max_shift=t["max_shift"], min_scale=t.get("min_scale", 1.0),
                  rot90=t.get("rot90", False), tile=d.get("tile"), grid=d.get("tile_grid", (3, 2)))


def photos_per_batch(cfg: dict, batch_size: int) -> int:
    """A prediction batch size given in images of the old size, divided among the tiles when tiling."""
    d = cfg["data"]
    if not d.get("tile"):
        return batch_size
    g = d.get("tile_grid", (3, 2))
    return max(1, batch_size // (g[0] * g[1]))


def worker_init(worker_id: int) -> None:
    # each DataLoader worker gets its own numpy stream, derived from torch's seed
    np.random.seed(torch.initial_seed() % 2**32)
