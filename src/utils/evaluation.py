# evaluation.py
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, cohen_kappa_score
import seaborn as sns

def pixel_accuracy(preds, labels, mask=None):
    if mask is not None:
        valid_mask = mask > 0
        if valid_mask.sum() == 0:
            return 0.0
        correct = ((preds == labels) & valid_mask).sum()
        total = valid_mask.sum()
    else:
        correct = (preds == labels).sum()
        total = labels.numel()
    return correct / total
#平均交并比
def mean_iou(preds, labels, num_classes, mask=None):
    ious = []
    for cls in range(num_classes):
        pred_inds = preds == cls
        label_inds = labels == cls
        
        if mask is not None:
            valid_mask = mask > 0
            pred_inds = pred_inds & valid_mask
            label_inds = label_inds & valid_mask
            
        intersection = (pred_inds & label_inds).sum().item()
        union = (pred_inds | label_inds).sum().item()
        if union == 0:
            ious.append(np.nan)
        else:
            ious.append(intersection / union)
    return np.nanmean(ious)
def class_accuracy(preds, labels, num_classes, mask=None):
    acc_per_class = []
    for cls in range(num_classes):
        cls_mask = labels == cls
        
        if mask is not None:
            valid_mask = mask > 0
            cls_mask = cls_mask & valid_mask
            
        if cls_mask.sum() == 0:
            acc_per_class.append(np.nan)
            continue
        correct = (preds[cls_mask] == labels[cls_mask]).sum().item()
        acc_per_class.append(correct / cls_mask.sum().item())
    return acc_per_class

def kappa_coefficient(preds, labels, mask=None):
    if mask is not None:
        valid_mask = mask > 0
        if valid_mask.sum() == 0:
            return 0.0
        preds_flat = preds[valid_mask].flatten()
        labels_flat = labels[valid_mask].flatten()
    else:
        preds_flat = preds.flatten()
        labels_flat = labels.flatten()
    return cohen_kappa_score(labels_flat.cpu().numpy(), preds_flat.cpu().numpy())

# 可视化预测结果与标签对比图
def visualize_predictions(image, label, pred, idx=0):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(image[0], cmap='gray')  # 展示第1通道（或根据需要选择）
    plt.title("SAR Band")

    plt.subplot(1, 3, 2)
    plt.imshow(label, cmap='tab20')
    plt.title("Ground Truth")

    plt.subplot(1, 3, 3)
    plt.imshow(pred, cmap='tab20')
    plt.title("Prediction")

    plt.suptitle(f"Sample #{idx}")
    plt.tight_layout()
    plt.show()
#混淆矩阵可视化
def plot_confusion_matrix(preds, labels, num_classes, class_names=None):
    cm = confusion_matrix(labels.flatten().cpu().numpy(), preds.flatten().cpu().numpy(), labels=range(num_classes))
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()
