import os
import re
import cv2
import numpy as np
from torch.utils.data import Dataset
from matplotlib import colors

# ----------------- 颜色表（供可视化用） -----------------
COLOR_MAP = [
    [0, 0, 0],
    [0.30196078431372547, 0.30196078431372547, 0.30196078431372547],
    [0.1568627450980392, 0.7450980392156863, 0.1568627450980392],
    [0.09803921568627451, 0.5882352941176471, 0.09803921568627451],
    [0.0392156862745098, 0.4117647058823529, 0.0392156862745098],
    [0.0392156862745098, 0.29411764705882354, 0.0392156862745098],
    [0.9607843137254902, 0.9607843137254902, 0.0],
    [0.9294117647058824, 0.6745098039215687, 0.0],
    [0.9411764705882353, 0.43137254901960786, 0.0],
    [0.6274509803921569, 0.0, 0.0],
    [0.9058823529411765, 0.0, 1.0],
]
PIXEL_SCALE = 255.0
BOUNDS = [0.0, 16.0, 31.0, 59.0, 74.0, 100.0, 133.0, 160.0, 181.0, 219.0, PIXEL_SCALE]
THRESHOLDS = (16, 74, 133, 160, 181, 219)

def gray2color(image, **kwargs):
    """将 0..255 的灰度图映射到自定义颜色；返回 RGB（三通道）。"""
    cmap = colors.ListedColormap(COLOR_MAP)
    norm = colors.BoundaryNorm(BOUNDS, cmap.N)
    rgba = cmap(norm(image))
    return rgba[..., :3]  # 去掉 alpha 通道，避免下游对 4 通道不兼容

def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"([0-9]+)", s)]

class SEVIR(Dataset):
    """
    目录结构：
      <data_root>/<type>/<seq_dir>/img_1.png ... img_K.png
    返回：
      imgs: [T, C, H, W]，float32，归一化到 [0,1]
    说明：
      - 读取自然序前 seq_len 帧；若不足则用最后一帧补齐到 seq_len
      - 按 img_size 统一 resize 与模型保持一致
    """
    def __init__(self, data_path: str, type: str, img_size: int = 192, seq_len: int = 15):
        self.data_type = type           # 'train' | 'valid' | 'test'
        self.data_root = data_path
        self.img_size = int(img_size)
        self.seq_len = max(1, int(seq_len))  # 兜底

        root = os.path.join(self.data_root, self.data_type)
        self.dirs = sorted(
            [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and not d.endswith("_advfield")],
            key=_natural_key
        )
        self.root = root

    def __len__(self):
        return len(self.dirs)

    @staticmethod
    def _to_chw(img_hw1: np.ndarray) -> np.ndarray:
        # (H,W,1) -> (1,H,W)
        return img_hw1.transpose(2, 0, 1)

    def _resize_gray(self, img: np.ndarray) -> np.ndarray:
        """将单通道灰度图 resize 到 (img_size, img_size)"""
        h, w = img.shape[:2]
        if (h, w) == (self.img_size, self.img_size):
            return img
        # 降采样用 AREA，升采样用 LINEAR
        interp = cv2.INTER_AREA if (h >= self.img_size and w >= self.img_size) else cv2.INTER_LINEAR
        return cv2.resize(img, (self.img_size, self.img_size), interpolation=interp)

    def __getitem__(self, index: int):
        seq_dir = os.path.join(self.root, self.dirs[index])

        # 只取形如 img_*.png 的文件并自然排序
        files = [f for f in os.listdir(seq_dir) if re.match(r"^img_\d+\.png$", f)]
        files = sorted(files, key=_natural_key)

        imgs = []
        for i in range(min(len(files), self.seq_len)):
            img_path = os.path.join(seq_dir, files[i])
            img = cv2.imread(img_path, 0)  # (H,W), uint8
            if img is None:
                raise FileNotFoundError(f"Failed to read image: {img_path}")
            img = self._resize_gray(img)
            img = img[:, :, np.newaxis]            # (H,W,1)
            img = self._to_chw(img)                # (1,H,W)
            imgs.append(img)

        # 若不足 seq_len，用最后一帧补齐（至少保证有1帧）
        if len(imgs) == 0:
            raise RuntimeError(f"No valid images found in: {seq_dir}")
        while len(imgs) < self.seq_len:
            imgs.append(imgs[-1].copy())

        imgs = np.asarray(imgs, dtype=np.float32) / 255.0  # [T,1,H,W] -> 0..1
        return imgs