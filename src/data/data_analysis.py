import os
import random
import numpy as np
import matplotlib.pyplot as plt
import tifffile as tiff
from collections import Counter
from tqdm import tqdm

# -------------------
# 🧩 通用读取函数
# -------------------
def read_tif(path):
    """
    读取 tif 文件，返回 numpy 数组
    """
    return tiff.imread(path)


# -------------------
# 📌 可视化样本 + 标签
# -------------------
def visualize_samples(sar_dir, label_dir, num_samples=3):
    """
    随机可视化 SAR 样本和对应标签，展示第1个和最后1个 SAR 波段 + 标签图
    """
    sar_files = sorted(os.listdir(sar_dir))
    label_files = sorted(os.listdir(label_dir))

    common_files = list(set(sar_files) & set(label_files))
    if len(common_files) == 0:
        raise ValueError("❌ 没有匹配的 SAR 和标签文件，请确保文件名一致")

    samples = random.sample(common_files, min(num_samples, len(common_files)))

    for filename in samples:
        sar_path = os.path.join(sar_dir, filename)
        label_path = os.path.join(label_dir, filename)

        sar = read_tif(sar_path)  # shape: [12, H, W]
        label = read_tif(label_path)  # shape: [H, W]

        if sar.ndim == 3 and sar.shape[0] != 12 and sar.shape[-1] == 12:
            sar = sar.transpose(2, 0, 1)

        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        axs[0].imshow(sar[0], cmap='gray')
        axs[0].set_title('SAR Band 1')
        axs[1].imshow(sar[-1], cmap='gray')
        axs[1].set_title('SAR Band 12')
        axs[2].imshow(label, cmap='tab20', vmin=0, vmax=10)
        axs[2].set_title('Label (0-10)')
        for ax in axs:
            ax.axis('off')
        plt.suptitle(f"Sample: {filename}")
        plt.tight_layout()
        plt.show()


# -------------------------------
# 📊 标签类别分布统计 + 可视化
# -------------------------------
def analyze_class_distribution(label_dir, class_names=None):
    """
    统计所有标签图中每个类别的像素数量，并可视化直方图
    """
    label_files = sorted(os.listdir(label_dir))
    total_counts = Counter()

    print("🔍 正在统计类别像素分布...")
    for filename in tqdm(label_files):
        label = read_tif(os.path.join(label_dir, filename))
        unique, counts = np.unique(label, return_counts=True)
        total_counts.update(dict(zip(unique, counts)))

    # 类别名（如未传入则默认 a, b, ..., k）
    if class_names is None:
        class_names = [chr(ord('a') + i) for i in range(11)]

    values = [total_counts.get(i, 0) for i in range(11)]
    plt.figure(figsize=(10, 5))
    bars = plt.bar(class_names, values, color='skyblue')
    plt.title("Class Distribution (Pixel Count)")
    plt.xlabel("Class")
    plt.ylabel("Pixel Count")
    plt.xticks(rotation=45)
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(val),
                 ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    plt.show()

    return dict(zip(class_names, values))


# ----------------------------
# 🔬 可视化 SAR 时序波段
# ----------------------------
def visualize_sar_bands(sar_dir, sample_index=0):
    """
    可视化某个 SAR 图像的全部 12 个波段（时序）
    """
    sar_files = sorted(os.listdir(sar_dir))
    if sample_index >= len(sar_files):
        raise IndexError(f"❌ sample_index 超出范围（最大 {len(sar_files)-1}）")

    sar_path = os.path.join(sar_dir, sar_files[sample_index])
    sar = read_tif(sar_path)  # shape: [12, H, W]

    if sar.ndim == 3 and sar.shape[0] != 12 and sar.shape[-1] == 12:
        sar = sar.transpose(2, 0, 1)

    plt.figure(figsize=(16, 6))
    for i in range(12):
        plt.subplot(3, 4, i + 1)
        plt.imshow(sar[i], cmap='gray')
        plt.title(f'Band {i + 1}')
        plt.axis('off')
    plt.suptitle(f"All 12 SAR Bands: {sar_files[sample_index]}")
    plt.tight_layout()
    plt.show()
