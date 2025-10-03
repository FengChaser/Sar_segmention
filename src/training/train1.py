import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from dataloader import SARDataset
from model import UNet
import wandb
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# 🔍 类别名（可修改为具体农作物类型）
class_names = [chr(ord('a') + i) for i in range(11)]

# ✅ 可视化函数

def log_prediction_and_confusion(model, dataloader, device, class_names, epoch, num_samples=3):
    model.eval()
    all_preds = []
    all_labels = []
    images_logged = 0

    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)

            # ✅ 可视化预测 vs 标签
            if images_logged < num_samples:
                for i in range(min(imgs.size(0), num_samples - images_logged)):
                    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
                    axs[0].imshow(labels[i].cpu().numpy(), cmap='tab20')
                    axs[0].set_title("Ground Truth")
                    axs[1].imshow(preds[i].cpu().numpy(), cmap='tab20')
                    axs[1].set_title("Prediction")
                    for ax in axs:
                        ax.axis("off")
                    plt.tight_layout()
                    wandb.log({f"Pred_vs_GT/Epoch_{epoch}_Sample_{i}": wandb.Image(fig)})
                    plt.close(fig)
                images_logged += imgs.size(0)

            all_preds.append(preds.cpu().numpy().flatten())
            all_labels.append(labels.cpu().numpy().flatten())

            if images_logged >= num_samples:
                break

    # ✅ 混淆矩阵
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    fig_cm = plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix - Epoch {epoch}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    wandb.log({f"Confusion_Matrix/Epoch_{epoch}": wandb.Image(fig_cm)})
    plt.close(fig_cm)


def train():
    # 🧠 初始化 wandb
    wandb.init(
        project="SAR-segmentation",
        name="unet_baseline",
        config={
            "epochs": 30,
            "batch_size": 8,
            "lr": 1e-3,
            "model": "UNet",
            "optimizer": "Adam",
            "loss": "CrossEntropyLoss",
            "val_split": 0.2,
            "in_channels": 12,
            "num_classes": 11
        }
    )

    config = wandb.config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 📂 加载数据
    all_ids = sorted(os.listdir('dataset/sar'))
    train_ids, val_ids = train_test_split(all_ids, test_size=config.val_split, random_state=42)

    train_ds = SARDataset('dataset/sar', 'dataset/label')
    train_ds.sar_paths = [os.path.join('dataset/sar', f) for f in train_ids]
    train_ds.label_paths = [os.path.join('dataset/label', f) for f in train_ids]

    val_ds = SARDataset('dataset/sar', 'dataset/label')
    val_ds.sar_paths = [os.path.join('dataset/sar', f) for f in val_ids]
    val_ds.label_paths = [os.path.join('dataset/label', f) for f in val_ids]

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size)

    # 🧠 模型与优化器
    model = UNet(in_channels=config.in_channels, num_classes=config.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.lr)

    best_val_loss = float('inf')

    for epoch in range(config.epochs):
        model.train()
        train_loss = 0.0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # 🔍 验证
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
        avg_val_loss = val_loss / len(val_loader)

        print(f"[Epoch {epoch+1}] Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # 📊 wandb日志记录
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss
        })

        # 📷 每隔5轮记录可视化图像和混淆矩阵
        if (epoch + 1) % 5 == 0:
            log_prediction_and_confusion(model, val_loader, device, class_names, epoch + 1)

        # 💾 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "best_model.pth")
            print("✅ Saved Best Model")

    wandb.watch(model, log="all")

if __name__ == "__main__":
    train()
