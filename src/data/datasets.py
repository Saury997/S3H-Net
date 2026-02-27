# src/data/datasets.py
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

from ..utils.misc import list_image_files, stem


IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".npy")


def _load_2d(path: str, image_channels: int) -> np.ndarray:
    """Load image or mask as 2D numpy array.

    - For image: returns float32 array (H, W) or (H, W, C)
    - For mask : returns float32 array (H, W)
    """
    if path.lower().endswith(".npy"):
        arr = np.load(path)
        if arr.ndim == 3 and arr.shape[0] in (1, 3):
            # (C,H,W) -> (H,W,C)
            arr = np.transpose(arr, (1, 2, 0))
        return arr.astype(np.float32)

    img = Image.open(path)
    # keep original mode, later convert
    arr = np.array(img)
    return arr.astype(np.float32)


def _ensure_channels(arr: np.ndarray, image_channels: int) -> np.ndarray:
    if arr.ndim == 2:
        if image_channels == 1:
            return arr[..., None]  # (H,W,1)
        # expand to 3 channels
        return np.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim == 3:
        if arr.shape[-1] == image_channels:
            return arr
        if image_channels == 1:
            # convert RGB -> gray by simple average
            return arr.mean(axis=-1, keepdims=True)
        if arr.shape[-1] == 1 and image_channels == 3:
            return np.repeat(arr, 3, axis=-1)
    raise ValueError(f"Unsupported image shape {arr.shape} for image_channels={image_channels}")


@dataclass
class SamplePaths:
    image_path: str
    mask_path: str


class ImageMaskDataset(Dataset):
    """Generic 2D segmentation dataset supporting binary and multiclass label maps.

    Pairing rule: match by basename *stem* (without extension).

    Modes:
      - task="binary": returns mask float tensor (1,H,W) in {0,1}
      - task="multiclass": returns mask long tensor (H,W) with values in [0, num_classes-1]
    """

    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        image_channels: int = 1,
        transform: Optional[Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
        mask_threshold: float = 0.5,
        task: str = "binary",
        num_classes: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.image_channels = int(image_channels)
        self.transform = transform
        self.mask_threshold = float(mask_threshold)

        self.task = str(task).lower()
        if self.task not in ("binary", "multiclass"):
            raise ValueError(f"Unknown task='{task}'. Use 'binary' or 'multiclass'.")
        self.num_classes = int(num_classes) if num_classes is not None else None
        if self.task == "multiclass" and (self.num_classes is None or self.num_classes < 2):
            raise ValueError("For task='multiclass', num_classes must be provided and >= 2.")

        img_files = list_image_files(images_dir, IMG_EXTS)
        msk_files = list_image_files(masks_dir, IMG_EXTS)

        img_map = {stem(p): p for p in img_files}
        msk_map = {stem(p): p for p in msk_files}

        keys = sorted(set(img_map.keys()) & set(msk_map.keys()))
        if len(keys) == 0:
            raise RuntimeError(
                f"No matched image-mask pairs found. images_dir={images_dir}, masks_dir={masks_dir}\n"
                "Hint: make sure basenames match, e.g. case001.png <-> case001.png"
            )

        self.samples: Sequence[SamplePaths] = [SamplePaths(img_map[k], msk_map[k]) for k in keys]

    def __len__(self) -> int:
        return len(self.samples)

    def _postprocess_mask_binary(self, msk: np.ndarray) -> torch.Tensor:
        # msk: (H,W) float in [0,1] or uint8-like
        if msk.max() > 1.5:
            msk = msk / 255.0
        msk_t = torch.from_numpy(msk[None, ...]).float()  # (1,H,W)
        msk_t = (msk_t >= self.mask_threshold).float()
        return msk_t

    def _postprocess_mask_multiclass(self, msk: np.ndarray) -> torch.Tensor:
        C = self.num_classes  # type: ignore
        m = msk
        if m.dtype != np.int32 and m.dtype != np.int64:
            m = m.astype(np.float32)

        mmax = float(m.max()) if m.size > 0 else 0.0
        if mmax <= (C - 1) + 1e-6:
            lab = np.rint(m).astype(np.int64)
        else:
            lab = np.rint((m / 255.0) * (C - 1)).astype(np.int64)

        lab = np.clip(lab, 0, C - 1).astype(np.int64)
        return torch.from_numpy(lab).long()  # (H,W)

    def __getitem__(self, idx: int) -> dict:
        sp = self.samples[idx]
        img = _load_2d(sp.image_path, self.image_channels)
        msk = _load_2d(sp.mask_path, 1)

        img = _ensure_channels(img, self.image_channels)  # (H,W,C)
        if msk.ndim == 3:
            msk = msk[..., 0]  # (H,W)

        # normalize image to [0,1] if uint8-like
        if img.max() > 1.5:
            img_min, img_max = img.min(), img.max()
            img = (img - img_min) / (img_max - img_min)  # min-max normalization

        # to tensor: image (C,H,W)
        img_t = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()

        # mask tensor depending on task
        if self.task == "binary":
            msk_t = self._postprocess_mask_binary(msk)          # (1,H,W) float
        else:
            msk_t = self._postprocess_mask_multiclass(msk)      # (H,W) long

        if self.transform is not None:
            img_t, msk_t = self.transform(img_t, msk_t)

        return dict(
            image=img_t,
            mask=msk_t,
            id=os.path.splitext(os.path.basename(sp.image_path))[0],
        )

