# dataloader.py
import os
import torch
from torch.utils.data import Dataset
import numpy as np
from osgeo import gdal

class SARDataset(Dataset):
    def __init__(self, sar_dir, label_dir, transform=None):
        self.sar_paths = sorted([os.path.join(sar_dir, f) for f in os.listdir(sar_dir)])
        self.label_paths = sorted([os.path.join(label_dir, f) for f in os.listdir(label_dir)])
        self.transform = transform

    def __len__(self):
        return len(self.sar_paths)

    def __getitem__(self, idx):
        sar = self.read_tif(self.sar_paths[idx])  # (C, H, W)
        label = self.read_tif(self.label_paths[idx])  # (H, W)
        if label.ndim == 3:
            label = label[0]

        sar = sar.astype(np.float32)
        label = label.astype(np.int64)
        
        # 生成mask：1表示有效像素（农作物区域），0表示背景像素
        # 背景像素（label=0）的mask值为0，农作物像素（label>0）的mask值为1
        mask = (label > 0).astype(np.float32)

        if self.transform:
            # 你可以引入 albumentations 等进行增强
            pass

        return torch.tensor(sar), torch.tensor(label), torch.tensor(mask)

    def read_tif(self, path):
        ds = gdal.Open(path)
        return ds.ReadAsArray()
