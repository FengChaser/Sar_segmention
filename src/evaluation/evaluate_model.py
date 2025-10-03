import os
import sys
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, cohen_kappa_score
import seaborn as sns
from sklearn.model_selection import train_test_split
from PIL import Image
import random
from collections import Counter

# 添加项目路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from data.dataloader import SARDataset
from models.model import UNet
from models.swin_transformer import SwinTransformerSegmentation
from utils.evaluation import pixel_accuracy, mean_iou, class_accuracy, kappa_coefficient, plot_confusion_matrix

CLASS_NAMES = ["bg"] + list("abcdefghijk")  # 12类：背景+11个有效类别

def compute_detailed_metrics(preds, labels, num_classes, mask=None):
    """
    计算详细的评估指标
    """
    if mask is not None:
        valid_mask = mask > 0
        if valid_mask.sum() == 0:
            return {"OA": 0.0, "mIoU": 0.0, "F1": 0.0, "Kappa": 0.0}
        preds_flat = preds[valid_mask].flatten().cpu().numpy()
        labels_flat = labels[valid_mask].flatten().cpu().numpy()
    else:
        preds_flat = preds.flatten().cpu().numpy()
        labels_flat = labels.flatten().cpu().numpy()

    cm = confusion_matrix(labels_flat, preds_flat, labels=list(range(num_classes)))
    
    # Overall Accuracy (OA)
    OA = np.diag(cm).sum() / cm.sum()
    
    # 计算每个类别的IoU和F1
    IoUs = []
    F1_scores = []
    
    for i in range(num_classes):
        TP = cm[i, i]
        FP = cm[:, i].sum() - TP
        FN = cm[i, :].sum() - TP
        
        # IoU计算
        denom = TP + FP + FN
        IoU = TP / denom if denom != 0 else 0
        IoUs.append(IoU)
        
        # F1计算
        precision = TP / (TP + FP) if (TP + FP) != 0 else 0
        recall = TP / (TP + FN) if (TP + FN) != 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0
        F1_scores.append(f1)
    
    # 平均IoU
    mIoU = np.mean(IoUs)
    
    # 平均F1
    F1 = np.mean(F1_scores)
    
    # Kappa系数
    kappa = cohen_kappa_score(labels_flat, preds_flat)

    return {
        "OA": OA,
        "mIoU": mIoU,
        "F1": F1,
        "Kappa": kappa,
        "IoUs": IoUs,
        "F1_scores": F1_scores,
        "confusion_matrix": cm
    }

def load_model(model_path, model_type="swin", device="cuda"):
    """
    加载训练好的模型权重
    """
    if model_type.lower() == "unet":
        model = UNet(in_channels=12, num_classes=12)
    elif model_type.lower() == "swin":
        model = SwinTransformerSegmentation(
            img_size=128,
            patch_size=4,
            in_chans=12,
            num_classes=12,
            embed_dim=96,
            depths=[2, 2, 6, 2],
            num_heads=[3, 6, 12, 24],
            window_size=7
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    # 加载权重
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model = model.to(device)
    model.eval()
    
    print(f"✅ 成功加载模型权重: {model_path}")
    return model

def prepare_test_data(test_split=0.15):
    """
    准备测试数据集
    """
    def get_dominant_class(label_path):
        label = np.array(Image.open(label_path))
        unique, counts = np.unique(label, return_counts=True)
        return unique[np.argmax(counts)]

    all_ids = sorted(os.listdir('dataset/sar'))
    label_paths = [os.path.join('dataset/label', f) for f in all_ids]
    dominant_classes = [get_dominant_class(p) for p in label_paths]

    # 分离出测试集
    train_val_ids, test_ids = train_test_split(
        all_ids,
        test_size=test_split,
        random_state=42,
        stratify=dominant_classes
    )

    # 创建测试数据集
    test_ds = SARDataset('dataset/sar', 'dataset/label')
    test_ds.sar_paths = [os.path.join('dataset/sar', f) for f in test_ids]
    test_ds.label_paths = [os.path.join('dataset/label', f) for f in test_ids]
    
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
    
    print(f"📊 测试集样本数量: {len(test_ids)}")
    return test_loader

def evaluate_model(model, test_loader, device, save_results=True):
    """
    评估模型性能
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_masks = []
    
    print("🔍 开始模型评估...")
    
    with torch.no_grad():
        for i, (imgs, labels, masks) in enumerate(test_loader):
            imgs = imgs.to(device)
            labels = labels.to(device)
            masks = masks.to(device)
            
            # 前向推理
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_masks.append(masks.cpu())
            
            if (i + 1) % 10 == 0:
                print(f"处理进度: {i + 1}/{len(test_loader)}")
    
    # 合并所有批次的结果
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    all_masks = torch.cat(all_masks, dim=0)
    
    # 计算评估指标
    metrics = compute_detailed_metrics(all_preds, all_labels, 12, all_masks)
    
    # 打印结果
    print("\n" + "="*50)
    print("📊 模型评估结果")
    print("="*50)
    print(f"Overall Accuracy (OA): {metrics['OA']:.4f}")
    print(f"Mean IoU (mIoU): {metrics['mIoU']:.4f}")
    print(f"Mean F1 Score: {metrics['F1']:.4f}")
    print(f"Kappa Coefficient: {metrics['Kappa']:.4f}")
    
    print("\n各类别详细指标:")
    print("-"*40)
    for i, class_name in enumerate(CLASS_NAMES):
        print(f"类别 {i} ({class_name}): IoU={metrics['IoUs'][i]:.4f}, F1={metrics['F1_scores'][i]:.4f}")
    
    # 可视化混淆矩阵
    if save_results:
        # 创建输出目录
        output_dir = os.path.join(os.path.dirname(__file__), 'output')
        os.makedirs(output_dir, exist_ok=True)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues', 
                   xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'evaluation_confusion_matrix.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # 可视化预测样本 - 使用增强的可视化功能
        print("\n🎨 开始样本可视化...")
        
        # 提供多种可视化策略，重点使用最佳多样化策略
        strategies = ['best_diverse', 'diverse', 'best', 'balanced']
        
        for strategy in strategies:
            print(f"\n📊 使用 '{strategy}' 策略可视化样本...")
            try:
                # 对于最佳多样化策略，使用更多样本
                sample_count = 10 if strategy == 'best_diverse' else 6
                visualize_enhanced_samples(
                    model, test_loader, device, 
                    num_samples=sample_count, 
                    selection_strategy=strategy, 
                    output_dir=output_dir
                )
                print(f"✅ '{strategy}' 策略可视化完成")
            except Exception as e:
                print(f"❌ '{strategy}' 策略可视化失败: {str(e)}")
                # 如果出错，使用简单的随机可视化作为备选
                visualize_samples(model, test_loader, device, num_samples=5, output_dir=output_dir)
    
    return metrics

def select_diverse_samples(all_data, selection_strategy='random', num_samples=10):
    """
    根据不同策略选择多样化的样本
    
    Args:
        all_data: 包含(imgs, labels, masks, preds, ious)的列表
        selection_strategy: 选择策略 ('random', 'diverse', 'best', 'worst', 'balanced', 'best_diverse')
        num_samples: 选择的样本数量
    
    Returns:
        选中的样本索引列表
    """
    total_samples = len(all_data)
    
    if selection_strategy == 'random':
        return random.sample(range(total_samples), min(num_samples, total_samples))
    
    elif selection_strategy == 'diverse':
        # 基于类别分布的多样化选择
        class_samples = {}
        for idx, (_, labels, masks, _, _) in enumerate(all_data):
            # 计算每个样本的主要类别
            valid_mask = masks > 0
            if valid_mask.sum() > 0:
                valid_labels = labels[valid_mask]
                dominant_class = torch.mode(valid_labels.flatten())[0].item()
                if dominant_class not in class_samples:
                    class_samples[dominant_class] = []
                class_samples[dominant_class].append(idx)
        
        # 从每个类别中选择样本
        selected = []
        samples_per_class = max(1, num_samples // len(class_samples))
        for class_id, samples in class_samples.items():
            selected.extend(random.sample(samples, min(samples_per_class, len(samples))))
        
        # 如果还需要更多样本，随机补充
        if len(selected) < num_samples:
            remaining = set(range(total_samples)) - set(selected)
            selected.extend(random.sample(list(remaining), 
                                        min(num_samples - len(selected), len(remaining))))
        
        return selected[:num_samples]
    
    elif selection_strategy == 'best':
        # 选择IoU最高的样本
        ious = [data[4] for data in all_data]
        sorted_indices = sorted(range(len(ious)), key=lambda i: ious[i], reverse=True)
        return sorted_indices[:num_samples]
    
    elif selection_strategy == 'worst':
        # 选择IoU最低的样本
        ious = [data[4] for data in all_data]
        sorted_indices = sorted(range(len(ious)), key=lambda i: ious[i])
        return sorted_indices[:num_samples]
    
    elif selection_strategy == 'balanced':
        # 平衡选择：一部分最好，一部分最差，一部分随机
        ious = [data[4] for data in all_data]
        sorted_indices = sorted(range(len(ious)), key=lambda i: ious[i], reverse=True)
        
        best_count = num_samples // 3
        worst_count = num_samples // 3
        random_count = num_samples - best_count - worst_count
        
        selected = []
        selected.extend(sorted_indices[:best_count])  # 最好的
        selected.extend(sorted_indices[-worst_count:])  # 最差的
        
        # 随机选择中等的
        middle_range = sorted_indices[best_count:-worst_count] if worst_count > 0 else sorted_indices[best_count:]
        if len(middle_range) > 0 and random_count > 0:
            selected.extend(random.sample(middle_range, min(random_count, len(middle_range))))
        
        return selected[:num_samples]
    
    elif selection_strategy == 'best_diverse':
        # 选择效果最好且包含多个不同分类的样本
        print("🎯 使用最佳多样化策略：选择高IoU且包含多个不同分类的样本...")
        
        # 首先按IoU排序，选择前30%的高质量样本
        ious = [data[4] for data in all_data]
        sorted_indices = sorted(range(len(ious)), key=lambda i: ious[i], reverse=True)
        top_samples_count = max(num_samples * 3, len(sorted_indices) // 3)  # 从前30%中选择
        candidate_indices = sorted_indices[:top_samples_count]
        
        # 分析候选样本的类别分布
        class_samples = {}
        for idx in candidate_indices:
            _, labels, masks, _, iou = all_data[idx]
            valid_mask = masks > 0
            if valid_mask.sum() > 0:
                valid_labels = labels[valid_mask]
                # 计算类别分布（不只是主要类别）
                unique_classes, counts = torch.unique(valid_labels, return_counts=True)
                # 只考虑占比超过5%的类别
                total_pixels = valid_labels.numel()
                significant_classes = []
                for cls, count in zip(unique_classes, counts):
                    if count.float() / total_pixels > 0.05:  # 占比超过5%
                        significant_classes.append(cls.item())
                
                # 为每个显著类别记录这个样本
                for cls in significant_classes:
                    if cls not in class_samples:
                        class_samples[cls] = []
                    class_samples[cls].append((idx, iou, len(significant_classes)))
        
        # 优先选择包含多个类别且IoU高的样本
        selected = []
        used_classes = set()
        
        # 按类别数量和IoU排序所有候选样本
        all_candidates = []
        for cls, samples in class_samples.items():
            for idx, iou, class_count in samples:
                all_candidates.append((idx, iou, class_count, cls))
        
        # 按类别数量（降序）和IoU（降序）排序
        all_candidates.sort(key=lambda x: (x[2], x[1]), reverse=True)
        
        # 贪心选择：优先选择类别多样性高的样本
        for idx, iou, class_count, main_cls in all_candidates:
            if len(selected) >= num_samples:
                break
            
            # 检查这个样本是否能增加类别多样性
            _, labels, masks, _, _ = all_data[idx]
            valid_mask = masks > 0
            if valid_mask.sum() > 0:
                valid_labels = labels[valid_mask]
                unique_classes = torch.unique(valid_labels)
                sample_classes = set(unique_classes.tolist())
                
                # 如果这个样本包含新的类别或者我们还没有足够的样本，就选择它
                new_classes = sample_classes - used_classes
                if (len(new_classes) > 0 or len(selected) < num_samples // 2) and idx not in [s[0] for s in selected]:
                    selected.append((idx, iou, class_count))
                    used_classes.update(sample_classes)
        
        # 如果还需要更多样本，从剩余的高IoU样本中选择
        if len(selected) < num_samples:
            remaining_candidates = [idx for idx in candidate_indices if idx not in [s[0] for s in selected]]
            remaining_ious = [(idx, all_data[idx][4]) for idx in remaining_candidates]
            remaining_ious.sort(key=lambda x: x[1], reverse=True)
            
            for idx, iou in remaining_ious:
                if len(selected) >= num_samples:
                    break
                selected.append((idx, iou, 1))
        
        # 返回选中的样本索引
        final_indices = [s[0] for s in selected[:num_samples]]
        
        # 打印选择统计
        print(f"📊 最佳多样化选择统计:")
        print(f"   - 覆盖的类别数: {len(used_classes)}")
        print(f"   - 类别列表: {sorted(list(used_classes))}")
        avg_iou = np.mean([all_data[idx][4] for idx in final_indices])
        print(f"   - 平均IoU: {avg_iou:.4f}")
        
        return final_indices
    
    else:
        raise ValueError(f"Unknown selection strategy: {selection_strategy}")

def compute_sample_iou(pred, label, mask, num_classes=12):
    """
    计算单个样本的IoU
    """
    if mask is not None:
        valid_mask = mask > 0
        if valid_mask.sum() == 0:
            return 0.0
        pred_flat = pred[valid_mask].flatten()
        label_flat = label[valid_mask].flatten()
    else:
        pred_flat = pred.flatten()
        label_flat = label.flatten()
    
    ious = []
    for i in range(num_classes):
        pred_i = (pred_flat == i)
        label_i = (label_flat == i)
        intersection = (pred_i & label_i).sum().float()
        union = (pred_i | label_i).sum().float()
        if union > 0:
            ious.append((intersection / union).item())
        else:
            ious.append(1.0 if intersection == 0 else 0.0)
    
    return np.mean(ious)

def visualize_enhanced_samples(model, test_loader, device, num_samples=10, 
                             selection_strategy='diverse', output_dir='.'):
    """
    增强的样本可视化函数
    
    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 计算设备
        num_samples: 可视化样本数量
        selection_strategy: 样本选择策略
        output_dir: 输出目录
    """
    model.eval()
    all_data = []
    
    print(f"🔍 收集所有测试样本数据用于{selection_strategy}选择...")
    
    # 收集所有样本的数据
    with torch.no_grad():
        for batch_idx, (imgs, labels, masks) in enumerate(test_loader):
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)
            
            for i in range(imgs.size(0)):
                # 计算每个样本的IoU
                sample_iou = compute_sample_iou(
                    preds[i].cpu(), labels[i].cpu(), masks[i].cpu()
                )
                
                all_data.append((
                    imgs[i].cpu(),
                    labels[i].cpu(), 
                    masks[i].cpu(),
                    preds[i].cpu(),
                    sample_iou
                ))
            
            if (batch_idx + 1) % 10 == 0:
                print(f"已处理 {batch_idx + 1}/{len(test_loader)} 个批次")
    
    print(f"📊 总共收集了 {len(all_data)} 个样本")
    
    # 选择要可视化的样本
    selected_indices = select_diverse_samples(all_data, selection_strategy, num_samples)
    
    print(f"🎯 使用 '{selection_strategy}' 策略选择了 {len(selected_indices)} 个样本")
    
    # 统计选中样本的类别分布
    class_distribution = Counter()
    iou_scores = []
    
    for idx in selected_indices:
        _, labels, masks, _, iou = all_data[idx]
        iou_scores.append(iou)
        
        # 统计主要类别
        valid_mask = masks > 0
        if valid_mask.sum() > 0:
            valid_labels = labels[valid_mask]
            dominant_class = torch.mode(valid_labels.flatten())[0].item()
            class_distribution[dominant_class] += 1
    
    # 打印选择统计
    print(f"\n📈 选中样本统计:")
    print(f"IoU范围: {min(iou_scores):.4f} - {max(iou_scores):.4f}")
    print(f"平均IoU: {np.mean(iou_scores):.4f}")
    print(f"类别分布: {dict(class_distribution)}")
    
    # 可视化选中的样本
    for i, idx in enumerate(selected_indices):
        img, label, mask, pred, iou = all_data[idx]
        
        # 创建增强的可视化 - 扩大图像尺寸
        fig, axes = plt.subplots(2, 3, figsize=(24, 16))
        
        # 第一行：SAR图像的不同月份通道
        axes[0, 0].imshow(img[0].numpy(), cmap='gray')
        axes[0, 0].set_title('VH 1月份')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(img[5].numpy(), cmap='gray')  # 6月份
        axes[0, 1].set_title('VH 6月份')
        axes[0, 1].axis('off')
        
        # 多时相合成图像（使用1月、6月、12月）
        if img.shape[0] >= 12:
            temporal_img = np.stack([img[0].numpy(), img[5].numpy(), img[11].numpy()], axis=-1)
            temporal_img = (temporal_img - temporal_img.min()) / (temporal_img.max() - temporal_img.min())
            axes[0, 2].imshow(temporal_img)
            axes[0, 2].set_title('多时相合成\n(1月-6月-12月)')
        else:
            axes[0, 2].imshow(img[0].numpy(), cmap='viridis')
            axes[0, 2].set_title('VH 后向散射系数')
        axes[0, 2].axis('off')
        
        # 第二行：标签、预测和差异
        axes[1, 0].imshow(label.numpy(), cmap='tab20', vmin=0, vmax=11)
        axes[1, 0].set_title('Ground Truth')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(pred.numpy(), cmap='tab20', vmin=0, vmax=11)
        axes[1, 1].set_title('Prediction')
        axes[1, 1].axis('off')
        
        # 差异图：正确=绿色，错误=红色，背景=黑色
        diff = np.zeros((*label.shape, 3))
        correct_mask = (label == pred) & (mask > 0)
        incorrect_mask = (label != pred) & (mask > 0)
        
        diff[correct_mask] = [0, 1, 0]  # 绿色表示正确
        diff[incorrect_mask] = [1, 0, 0]  # 红色表示错误
        
        axes[1, 2].imshow(diff)
        axes[1, 2].set_title(f'Difference Map\n(IoU: {iou:.4f})')
        axes[1, 2].axis('off')
        
        # 添加类别分布信息
        valid_mask_np = mask.numpy() > 0
        if valid_mask_np.sum() > 0:
            valid_labels = label.numpy()[valid_mask_np]
            valid_preds = pred.numpy()[valid_mask_np]
            
            label_counts = Counter(valid_labels.flatten())
            pred_counts = Counter(valid_preds.flatten())
            
            info_text = f"Sample {i+1} (Index: {idx})\n"
            info_text += f"Strategy: {selection_strategy}\n"
            info_text += f"IoU: {iou:.4f}\n"
            info_text += f"Dominant GT Class: {max(label_counts, key=label_counts.get)}\n"
            info_text += f"Dominant Pred Class: {max(pred_counts, key=pred_counts.get)}"
            
            plt.suptitle(info_text, fontsize=12, y=0.98)
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.90)
        
        # 保存图像
        filename = f'enhanced_sample_{i+1}_{selection_strategy}_iou{iou:.3f}.png'
        plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ 已保存样本 {i+1}: {filename}")

def visualize_samples(model, test_loader, device, num_samples=5, output_dir='.'):
    """
    保持原有的简单可视化函数以向后兼容
    """
    visualize_enhanced_samples(model, test_loader, device, num_samples, 'random', output_dir)

def main():
    """
    主评估函数
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  使用设备: {device}")
    
    # 可选择要评估的模型
    model_choices = {
        "1": ("best_model/SwinTransformer_Adam_maskCELoss_with_mask_20250619_230005.pth", "swin"),
        "2": ("best_model/UNet_Adam_maskCELoss_with_mask_20250611_185910.pth", "unet")
    }
    
    print("请选择要评估的模型:")
    print("1. SwinTransformer 模型")
    print("2. UNet 模型")
    
    choice = input("请输入选择 (1 或 2): ").strip()
    
    if choice not in model_choices:
        print("❌ 无效选择，默认使用 SwinTransformer 模型")
        choice = "1"
    
    model_path, model_type = model_choices[choice]
    
    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        return
    
    # 可视化选项
    print("\n请选择可视化模式:")
    print("1. 标准可视化 (随机选择5个样本)")
    print("2. 增强可视化 (多种策略，每种8个样本)")
    print("3. 自定义可视化 (选择特定策略)")
    
    viz_choice = input("请输入选择 (1, 2 或 3): ").strip()
    
    # 加载模型
    model = load_model(model_path, model_type, device)
    
    # 准备测试数据
    test_loader = prepare_test_data()
    
    # 评估模型
    if viz_choice == "1":
        # 标准评估，简单可视化
        metrics = evaluate_model_simple(model, test_loader, device)
    elif viz_choice == "2":
        # 增强评估，多种策略可视化
        metrics = evaluate_model(model, test_loader, device)
    elif viz_choice == "3":
        # 自定义可视化
        print("\n可用的样本选择策略:")
        strategies = ['random', 'diverse', 'best', 'worst', 'balanced', 'best_diverse']
        for i, strategy in enumerate(strategies, 1):
            descriptions = {
                'random': '随机选择样本',
                'diverse': '多样化选择（每个类别均匀分布）',
                'best': '选择IoU最高的样本',
                'worst': '选择IoU最低的样本',
                'balanced': '平衡选择（最好+最差+随机）',
                'best_diverse': '最佳多样化选择（高IoU且包含4-5个不同分类）'
            }
            print(f"{i}. {strategy} - {descriptions[strategy]}")
        
        strategy_choice = input("请选择策略 (1-6): ").strip()
        strategy_map = {'1': 'random', '2': 'diverse', '3': 'best', '4': 'worst', '5': 'balanced', '6': 'best_diverse'}
        selected_strategy = strategy_map.get(strategy_choice, 'diverse')
        
        num_samples = input("请输入要可视化的样本数量 (默认10): ").strip()
        try:
            num_samples = int(num_samples) if num_samples else 10
        except ValueError:
            num_samples = 10
        
        metrics = evaluate_model_custom(model, test_loader, device, selected_strategy, num_samples)
    else:
        print("❌ 无效选择，使用标准可视化")
        metrics = evaluate_model_simple(model, test_loader, device)
    
    print("\n✅ 评估完成！结果已保存到 src/evaluation/output/ 文件夹中。")
    
    # 打印最终总结
    print("\n" + "="*60)
    print("📊 最终评估总结")
    print("="*60)
    print(f"模型类型: {model_type.upper()}")
    print(f"Overall Accuracy: {metrics['OA']:.4f}")
    print(f"Mean IoU: {metrics['mIoU']:.4f}")
    print(f"Mean F1 Score: {metrics['F1']:.4f}")
    print(f"Kappa Coefficient: {metrics['Kappa']:.4f}")
    print("="*60)

def evaluate_model_simple(model, test_loader, device):
    """
    简单评估模式，只进行基本的指标计算和简单可视化
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_masks = []
    
    print("🔍 开始模型评估...")
    
    with torch.no_grad():
        for i, (imgs, labels, masks) in enumerate(test_loader):
            imgs = imgs.to(device)
            labels = labels.to(device)
            masks = masks.to(device)
            
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_masks.append(masks.cpu())
            
            if (i + 1) % 10 == 0:
                print(f"处理进度: {i + 1}/{len(test_loader)}")
    
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    all_masks = torch.cat(all_masks, dim=0)
    
    metrics = compute_detailed_metrics(all_preds, all_labels, 12, all_masks)
    
    # 打印结果
    print("\n" + "="*50)
    print("📊 模型评估结果")
    print("="*50)
    print(f"Overall Accuracy (OA): {metrics['OA']:.4f}")
    print(f"Mean IoU (mIoU): {metrics['mIoU']:.4f}")
    print(f"Mean F1 Score: {metrics['F1']:.4f}")
    print(f"Kappa Coefficient: {metrics['Kappa']:.4f}")
    
    # 创建输出目录
    output_dir = os.path.join(os.path.dirname(__file__), 'output')
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存混淆矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues', 
               xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'simple_confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    # 简单可视化
    visualize_samples(model, test_loader, device, num_samples=5, output_dir=output_dir)
    
    return metrics

def evaluate_model_custom(model, test_loader, device, strategy, num_samples):
    """
    自定义评估模式，使用指定的策略和样本数量
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_masks = []
    
    print("🔍 开始模型评估...")
    
    with torch.no_grad():
        for i, (imgs, labels, masks) in enumerate(test_loader):
            imgs = imgs.to(device)
            labels = labels.to(device)
            masks = masks.to(device)
            
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_masks.append(masks.cpu())
            
            if (i + 1) % 10 == 0:
                print(f"处理进度: {i + 1}/{len(test_loader)}")
    
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    all_masks = torch.cat(all_masks, dim=0)
    
    metrics = compute_detailed_metrics(all_preds, all_labels, 12, all_masks)
    
    # 打印结果
    print("\n" + "="*50)
    print("📊 模型评估结果")
    print("="*50)
    print(f"Overall Accuracy (OA): {metrics['OA']:.4f}")
    print(f"Mean IoU (mIoU): {metrics['mIoU']:.4f}")
    print(f"Mean F1 Score: {metrics['F1']:.4f}")
    print(f"Kappa Coefficient: {metrics['Kappa']:.4f}")
    
    # 创建输出目录
    output_dir = os.path.join(os.path.dirname(__file__), 'output')
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存混淆矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues', 
               xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f'Confusion Matrix - {strategy.title()} Strategy')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'custom_confusion_matrix_{strategy}.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    # 自定义可视化
    print(f"\n🎨 使用 '{strategy}' 策略可视化 {num_samples} 个样本...")
    visualize_enhanced_samples(model, test_loader, device, num_samples, strategy, output_dir)
    
    return metrics

if __name__ == "__main__":
    main()