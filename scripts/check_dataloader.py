# check_dataloader.py
from dataloader import SARDataset
from torch.utils.data import DataLoader

# 创建数据集
dataset = SARDataset("dataset/sar", "dataset/label")
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

# 取一个batch
images, labels = next(iter(dataloader))

print("📦 SAR图像维度:", images.shape)   # 应为 [B, 12, 128, 128]
print("🏷️ 标签维度:", labels.shape)      # 应为 [B, 128, 128]



from dataloader import SARDataset
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tiff
import os

# -------------------
# 🔁 检查 DataLoader
# -------------------
dataset = SARDataset("dataset/sar", "dataset/label")
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

images, labels = next(iter(dataloader))

print("📦 SAR图像维度:", images.shape)   # 应为 [B, 12, 128, 128]
print("🏷️ 标签维度:", labels.shape)      # 应为 [B, 128, 128]

# -------------------------------
# 🎯 可视化指定标签（例如 00001）
# -------------------------------
def visualize_label(path, class_names=None):
    label = tiff.imread(path)  # shape: [H, W]

    if class_names is None:
        class_names = [chr(ord('a') + i) for i in range(11)]  # ['a', 'b', ..., 'k']

    plt.figure(figsize=(6, 5))
    im = plt.imshow(label, cmap='tab20', vmin=0, vmax=10)
    plt.title(f"Label: {os.path.basename(path)}")
    plt.colorbar(im, ticks=range(11), label="Class Index")
    plt.clim(-0.5, 10.5)
    plt.xticks([])
    plt.yticks([])

    # 创建 legend（颜色 + 类名）
    import matplotlib.patches as mpatches
    cmap = plt.get_cmap('tab20')
    handles = [mpatches.Patch(color=cmap(i / 11), label=f"{i}: {class_names[i]}") for i in range(11)]
    plt.legend(handles=handles, bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

# 🖼️ 指定标签文件路径
label_path = "dataset/label/00001.tif"
visualize_label(label_path)
