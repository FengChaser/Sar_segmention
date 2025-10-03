import os
import numpy as np
from PIL import Image
import torch
from collections import Counter

def calculate_class_weights(label_dir):
    """
    计算数据集中各类别的权重
    """
    print("正在统计数据集中各类别的像素数量...")
    
    # 统计所有类别的像素数量
    class_counts = Counter()
    total_pixels = 0
    
    label_files = [f for f in os.listdir(label_dir) if f.endswith('.tif')]
    print(f"找到 {len(label_files)} 个标签文件")
    
    for i, filename in enumerate(label_files):
        if i % 100 == 0:
            print(f"处理进度: {i}/{len(label_files)}")
            
        label_path = os.path.join(label_dir, filename)
        try:
            label = np.array(Image.open(label_path))
            unique, counts = np.unique(label, return_counts=True)
            
            for cls, count in zip(unique, counts):
                class_counts[cls] += count
                total_pixels += count
                
        except Exception as e:
            print(f"处理文件 {filename} 时出错: {e}")
            continue
    
    print(f"\n总像素数: {total_pixels:,}")
    print("\n各类别像素统计:")
    
    # 按类别ID排序
    sorted_classes = sorted(class_counts.keys())
    
    for cls in sorted_classes:
        count = class_counts[cls]
        percentage = (count / total_pixels) * 100
        print(f"类别 {cls}: {count:,} 像素 ({percentage:.2f}%)")
    
    # 计算权重 - 使用反比例权重
    print("\n计算类别权重...")
    
    # 排除背景类别(类别0)，因为使用mask后背景像素会被忽略
    non_background_classes = [cls for cls in sorted_classes if cls != 0]
    non_background_pixels = sum(class_counts[cls] for cls in non_background_classes)
    
    print(f"排除背景后的有效像素数: {non_background_pixels:,}")
    print(f"背景像素数: {class_counts.get(0, 0):,}")
    
    # 方法1: 简单反比例权重 (仅针对非背景类别)
    weights_inverse = {}
    for cls in non_background_classes:
        if class_counts[cls] > 0:
            weights_inverse[cls] = non_background_pixels / (len(non_background_classes) * class_counts[cls])
    
    # 方法2: 平衡权重 (更常用，仅针对非背景类别)
    weights_balanced = {}
    for cls in non_background_classes:
        if class_counts[cls] > 0:
            weights_balanced[cls] = non_background_pixels / (2 * class_counts[cls])
    
    # 归一化权重，使最小权重为1
    min_weight_inverse = min(weights_inverse.values())
    min_weight_balanced = min(weights_balanced.values())
    
    weights_inverse_norm = {cls: w/min_weight_inverse for cls, w in weights_inverse.items()}
    weights_balanced_norm = {cls: w/min_weight_balanced for cls, w in weights_balanced.items()}
    
    print("\n=== 权重计算结果 ===")
    print("\n方法1 - 反比例权重 (归一化):")
    weight_list_inverse = []
    for cls in sorted_classes:
        if cls == 0:
            # 背景类别权重设为0，因为会被mask忽略
            weight = 0.0
            print(f"类别 {cls} (背景): {weight:.3f} (被mask忽略)")
        else:
            weight = weights_inverse_norm.get(cls, 1.0)
            print(f"类别 {cls}: {weight:.3f}")
        weight_list_inverse.append(weight)
    
    print("\n方法2 - 平衡权重 (归一化):")
    weight_list_balanced = []
    for cls in sorted_classes:
        if cls == 0:
            # 背景类别权重设为0，因为会被mask忽略
            weight = 0.0
            print(f"类别 {cls} (背景): {weight:.3f} (被mask忽略)")
        else:
            weight = weights_balanced_norm.get(cls, 1.0)
            print(f"类别 {cls}: {weight:.3f}")
        weight_list_balanced.append(weight)
    
    # 生成PyTorch代码
    print("\n=== PyTorch代码 ===")
    print("\n# 方法1 - 反比例权重:")
    print("weights = torch.tensor([")
    for i, weight in enumerate(weight_list_inverse):
        if sorted_classes[i] == 0:
            print(f"    {weight:.3f},  # 类别 {sorted_classes[i]} (背景，被mask忽略)")
        else:
            print(f"    {weight:.3f},  # 类别 {sorted_classes[i]}")
    print("], dtype=torch.float32).to(device)")
    
    print("\n# 方法2 - 平衡权重 (推荐):")
    print("weights = torch.tensor([")
    for i, weight in enumerate(weight_list_balanced):
        if sorted_classes[i] == 0:
            print(f"    {weight:.3f},  # 类别 {sorted_classes[i]} (背景，被mask忽略)")
        else:
            print(f"    {weight:.3f},  # 类别 {sorted_classes[i]}")
    print("], dtype=torch.float32).to(device)")
    
    return weight_list_balanced, sorted_classes

if __name__ == "__main__":
    # 数据集标签目录
    label_dir = "dataset/label"
    
    if not os.path.exists(label_dir):
        print(f"错误: 找不到标签目录 {label_dir}")
        print("请确保在项目根目录运行此脚本")
    else:
        weights, classes = calculate_class_weights(label_dir)
        print("\n权重计算完成！")
        print("建议使用方法2的平衡权重")