import warnings
import time
import glob
warnings.filterwarnings('ignore', category=FutureWarning, module='osgeo')
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from data.dataloader import SARDataset
from models.model import UNet,FCNResNet,DeepLabV3,SegNet
from models.swin_transformer import SwinTransformerSegmentation
import wandb
import numpy as np
from sklearn.metrics import confusion_matrix, cohen_kappa_score
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from models.losses import DiceLoss, IoULoss, maskCELoss
'''
$env:http_proxy="http://127.0.0.1:7897"
$env:https_proxy="http://127.0.0.1:7897"
python src/training/train.py
'''

CLASS_NAMES = ["bg"] + list("abcdefghijk")  # 12类：背景+11个有效类别

# ================== 📊 评估指标计算 ===================
def compute_metrics(preds, labels, num_classes):
    preds = preds.numpy().flatten()
    labels = labels.numpy().flatten()

    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))
    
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
    kappa = cohen_kappa_score(labels, preds)

    return {
        "OA": OA,
        "mIoU": mIoU,
        "F1": F1,
        "Kappa": kappa,
        "IoUs": IoUs,  # 每个类别的IoU
        "F1_scores": F1_scores,  # 每个类别的F1
        "confusion_matrix": cm
    }

# ================== 🏋️‍♂️ 训练 ===================
def train():
    # 设置wandb为离线模式
    os.environ["WANDB_MODE"] = "online"
    
    wandb.init(
        project="SAR-segmentation",
        name="SwinTransformer_Adam_maskCELoss_with_mask",
        config={
            "epochs": 100,
            "batch_size": 56,
            "lr": 0.5e-4,
            "model": "SwinTransformer",
            "optimizer": "Adam",
            "loss": "maskCELoss",  # 使用带mask的交叉熵损失
            "val_split": 0.2,
            "in_channels": 12,
            "num_classes": 12,
            "vis_interval": 5,
            "use_mask": True  # 标记使用mask机制
        }
    )

    config = wandb.config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_ids = sorted(os.listdir('dataset/sar'))
    ## ================== 🏋️‍♂️ 验证集划分 ===================
    #第一种：随机划分
    # train_ids, val_ids = train_test_split(all_ids, test_size=config.val_split, random_state=42)

    #第二种：按样本比例划分
    def get_dominant_class(label_path):
        label = np.array(Image.open(label_path))
        unique, counts = np.unique(label, return_counts=True)
        return unique[np.argmax(counts)]

    # 构造标签路径
    label_paths = [os.path.join('dataset/label', f) for f in all_ids]
    dominant_classes = [get_dominant_class(p) for p in label_paths]

    # 第一次划分：分离出测试集 (15%)
    train_val_ids, test_ids = train_test_split(
        all_ids,
        test_size=0.15,  # 测试集比例
        random_state=42,
        stratify=dominant_classes
    )

    # 重新计算用于第二次划分的 dominant_classes
    train_val_label_paths = [os.path.join('dataset/label', f) for f in train_val_ids]
    train_val_dominant_classes = [get_dominant_class(p) for p in train_val_label_paths]

    # 第二次划分：从 train_val_ids 中分离出训练集 (70% of total) 和验证集 (15% of total)
    # 验证集应占 train_val_ids 的 15 / (70 + 15) = 15 / 85 
    train_ids, val_ids = train_test_split(
        train_val_ids,
        test_size=15/85,  # 验证集相对于 train_val_ids 的比例
        random_state=43,  # 使用不同的 random_state
        stratify=train_val_dominant_classes
    )

    print(f"Total samples: {len(all_ids)}")
    print(f"Training samples: {len(train_ids)} ({len(train_ids)/len(all_ids)*100:.2f}%)")
    print(f"Validation samples: {len(val_ids)} ({len(val_ids)/len(all_ids)*100:.2f}%)")
    print(f"Test samples: {len(test_ids)} ({len(test_ids)/len(all_ids)*100:.2f}%)")


    train_ds = SARDataset('dataset/sar', 'dataset/label')
    train_ds.sar_paths = [os.path.join('dataset/sar', f) for f in train_ids]
    train_ds.label_paths = [os.path.join('dataset/label', f) for f in train_ids]

    val_ds = SARDataset('dataset/sar', 'dataset/label')
    val_ds.sar_paths = [os.path.join('dataset/sar', f) for f in val_ids]
    val_ds.label_paths = [os.path.join('dataset/label', f) for f in val_ids]

    test_ds = SARDataset('dataset/sar', 'dataset/label')
    test_ds.sar_paths = [os.path.join('dataset/sar', f) for f in test_ids]
    test_ds.label_paths = [os.path.join('dataset/label', f) for f in test_ids]

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, num_workers=2, pin_memory=True)


    ## ================== 🏋️‍♂️模型 ===================
    # 使用 UNet 模型
    # model = UNet(in_channels=config.in_channels, num_classes=config.num_classes).to(device)
    # model = DeepLabV3(in_channels=config.in_channels, num_classes=config.num_classes, dropout_rate=0.3).to(device)
    # 使用 FCN
    # model = FCNResNet(in_channels=config.in_channels, num_classes=config.num_classes).to(device)
    # # 使用 SegNet
    # model = SegNet(in_channels=config.in_channels, num_classes=config.num_classes).to(device)
    # 使用 Swin Transformer
    model = SwinTransformerSegmentation(
        img_size=128,
        patch_size=4,
        in_chans=config.in_channels,
        num_classes=config.num_classes,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7
    ).to(device)



    ## ================== 🏋️‍♂️ 损失函数 ===================
    # criterion = nn.CrossEntropyLoss()#IoULoss(),CombinedLoss，DiceLoss()
    weights = torch.tensor([
    0.000,  # 类别 0 (背景，被mask忽略)
    3.410,  # 类别 1
    1.255,  # 类别 2
    1.000,  # 类别 3
    3.971,  # 类别 4
    16.589, # 类别 5
    3.323,  # 类别 6
    8.470,  # 类别 7
    5.071,  # 类别 8
    4.595,  # 类别 9
    2.338,  # 类别 10
    7.102,  # 类别 11
], dtype=torch.float32).to(device)

    criterion = maskCELoss(weight=weights)

    # optimizer = optim.Adam(model.parameters(), lr=config.lr)
    optimizer = optim.Adam(model.parameters(), lr=config.lr, weight_decay=1e-4)
   
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=10, 
        verbose=True,
        min_lr=1e-7
    )

    best_val_loss = float('inf')

    for epoch in range(config.epochs):
        model.train()
        train_loss = 0.0

        for imgs, labels, mask in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            mask = mask.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels, mask)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # 验证阶段
        model.eval()
        val_loss = 0.0
        preds_all = []
        labels_all = []
        masks_all = []
        with torch.no_grad():
            for imgs, labels, mask in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                mask = mask.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels, mask)
                val_loss += loss.item()

                preds = outputs.argmax(dim=1).cpu()
                labels = labels.cpu()
                mask = mask.cpu()

                preds_all.append(preds)
                labels_all.append(labels)
                masks_all.append(mask)

        avg_val_loss = val_loss / len(val_loader)

        preds_all = torch.cat(preds_all, dim=0)
        labels_all = torch.cat(labels_all, dim=0)
        masks_all = torch.cat(masks_all, dim=0)

        # 只在有效像素上计算评估指标
        valid_mask = masks_all > 0
        if valid_mask.sum() > 0:
            preds_valid = preds_all[valid_mask]
            labels_valid = labels_all[valid_mask]
            metrics = compute_metrics(preds_valid, labels_valid, config.num_classes)
        else:
            # 如果没有有效像素，返回默认指标
            metrics = {"OA": 0.0, "mIoU": 0.0, "F1": 0.0, "Kappa": 0.0, "IoUs": [0.0] * config.num_classes, "F1_scores": [0.0] * config.num_classes}

        # 记录每个类别的IoU到wandb
        class_iou_dict = {f"IoU_class_{i}": metrics["IoUs"][i] for i in range(config.num_classes)}
        class_f1_dict = {f"F1_class_{i}": metrics["F1_scores"][i] for i in range(config.num_classes)}
        
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "OA": metrics["OA"],
            "mIoU": metrics["mIoU"],
            "F1": metrics["F1"],
            "Kappa": metrics["Kappa"],
            **class_iou_dict,  # 展开每个类别的IoU
            **class_f1_dict   # 展开每个类别的F1
        })


        print(f"[Epoch {epoch+1}] Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | OA: {metrics['OA']:.4f} | mIoU: {metrics['mIoU']:.4f} | F1: {metrics['F1']:.4f} | Kappa: {metrics['Kappa']:.4f}")
        scheduler.step(avg_val_loss)  # 添加这行
        # 可视化对比图 & 混淆矩阵
        if (epoch + 1) % config.vis_interval == 0:
            sample_img = imgs[0].cpu().numpy()[0]  # 显示 band 1
            pred_img = preds[0].cpu().numpy()
            true_img = labels[0].cpu().numpy()
            mask_img = mask[0].cpu().numpy()

            fig, axs = plt.subplots(1, 4, figsize=(16, 4))
            axs[0].imshow(sample_img, cmap="gray")
            axs[0].set_title("SAR Band 1")
            axs[1].imshow(true_img, cmap="tab20", vmin=0, vmax=config.num_classes-1)
            axs[1].set_title("Ground Truth")
            axs[2].imshow(pred_img, cmap="tab20", vmin=0, vmax=config.num_classes-1)
            axs[2].set_title("Prediction")
            axs[3].imshow(mask_img, cmap="gray")
            axs[3].set_title("Valid Mask")
            for ax in axs:
                ax.axis("off")
            wandb.log({"Visual Comparison": wandb.Image(fig)})
            plt.close()

            cm = metrics["confusion_matrix"]
            fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt="d", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cmap="Blues")
            ax_cm.set_xlabel("Predicted")
            ax_cm.set_ylabel("True")
            ax_cm.set_title("Confusion Matrix")
            wandb.log({"Confusion Matrix": wandb.Image(fig_cm)})
            plt.close()

        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            # 创建 best_model 文件夹（如果不存在）
            best_model_dir = "best_model"
            os.makedirs(best_model_dir, exist_ok=True)

            # 删除旧的最佳模型文件（如果存在）
            # 为了确保只保留当前训练轮次中最新的最佳模型，我们可以在每次保存新模型前，
            # 尝试删除之前以相同 wandb.run.name 开头的模型文件。
            # 注意：如果 wandb.run.name 未定义或为空，这可能会导致问题。
            # 更稳健的做法是记录下当前最佳模型的路径，并在找到更好的模型时删除旧的。
            # 这里我们简化处理，假设 wandb.run.name 是有效的。
            if hasattr(wandb.run, 'name') and wandb.run.name:
                for old_model_file in glob.glob(os.path.join(best_model_dir, f"{wandb.run.name}_*.pth")):
                    try:
                        os.remove(old_model_file)
                        print(f"Removed old best model: {old_model_file}")
                    except OSError as e:
                        print(f"Error removing old model {old_model_file}: {e}")
            
            # 使用 wandb run name 和时间戳确保文件名唯一
            timestamp = time.strftime('%Y%m%d_%H%M%S')
            save_path = os.path.join(best_model_dir, f"{wandb.run.name}_{timestamp}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"✅ Saved Best Model to {save_path}")
            
            # 更新 wandb artifact
            # 为了确保 artifact 名称的唯一性，并与文件名保持一致，我们使用 run name
            artifact_name = f'best_model-{wandb.run.name}' if hasattr(wandb.run, 'name') and wandb.run.name else f'best_model-{wandb.run.id}'
            artifact = wandb.Artifact(artifact_name, type='model')
            artifact.add_file(save_path)
            wandb.log_artifact(artifact, aliases=["latest", f"epoch_{epoch+1}"])

    wandb.watch(model, log="all")

    # 加载最佳模型进行测试
    print("Loading best model for testing...")
    best_model_path = None
    # 查找最新的 best_model 文件
    # 我们将从 best_model 文件夹中查找与当前 wandb run name 匹配的最新模型
    if hasattr(wandb.run, 'name') and wandb.run.name:
        model_files = glob.glob(os.path.join("best_model", f"{wandb.run.name}_*.pth"))
        if model_files:
            best_model_path = max(model_files, key=os.path.getctime)
            print(f"Found best model: {best_model_path}")
            model.load_state_dict(torch.load(best_model_path))
        else:
            print(f"Warning: No best model found for run name {wandb.run.name} in 'best_model' folder. Using the last epoch's model for testing.")
    else:
        print(f"Warning: wandb.run.name is not available. Cannot reliably find the best model. Using the last epoch's model for testing.")

    model.eval()
    test_loss = 0
    test_iou_scores = []
    test_dice_scores = []
    test_pixel_accuracy_scores = []
    test_all_preds = []
    test_all_labels = []

    with torch.no_grad():
        for sar_img, label_img in tqdm(test_loader, desc="Testing"):
            sar_img, label_img = sar_img.to(device), label_img.to(device)
            outputs = model(sar_img)
            loss = criterion(outputs, label_img)
            test_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            test_all_preds.append(preds.cpu().numpy())
            test_all_labels.append(label_img.cpu().numpy())

            # 计算指标
            iou = calculate_iou(preds, label_img, num_classes=config.num_classes)
            dice = calculate_dice(preds, label_img, num_classes=config.num_classes)
            pixel_acc = calculate_pixel_accuracy(preds, label_img)
            test_iou_scores.append(iou)
            test_dice_scores.append(dice)
            test_pixel_accuracy_scores.append(pixel_acc)

    avg_test_loss = test_loss / len(test_loader)
    avg_test_iou = np.mean([iou.cpu().numpy() for iou_list in test_iou_scores for iou in iou_list if iou is not None]) # 过滤 None 值
    avg_test_dice = np.mean([dice.cpu().numpy() for dice_list in test_dice_scores for dice in dice_list if dice is not None]) # 过滤 None 值
    avg_test_pixel_accuracy = np.mean([acc.cpu().numpy() for acc in test_pixel_accuracy_scores if acc is not None]) # 过滤 None 值

    print(f"Test Loss: {avg_test_loss:.4f}")
    print(f"Test IoU: {avg_test_iou:.4f}")
    print(f"Test Dice Score: {avg_test_dice:.4f}")
    print(f"Test Pixel Accuracy: {avg_test_pixel_accuracy:.4f}")

    wandb.log({
        "Test Loss": avg_test_loss,
        "Test IoU": avg_test_iou,
        "Test Dice Score": avg_test_dice,
        "Test Pixel Accuracy": avg_test_pixel_accuracy
    })

    # 生成并记录测试集的混淆矩阵
    test_all_preds_flat = np.concatenate([p.flatten() for p in test_all_preds])
    test_all_labels_flat = np.concatenate([l.flatten() for l in test_all_labels])
    # 忽略背景类别 (假设类别0是背景)
    mask = test_all_labels_flat != 0
    test_cm = confusion_matrix(test_all_labels_flat[mask], test_all_preds_flat[mask], labels=list(range(1, config.num_classes)))
    plt.figure(figsize=(12, 10))
    sns.heatmap(test_cm, annot=True, fmt='d', cmap='Blues', xticklabels=list(range(1, config.num_classes)), yticklabels=list(range(1, config.num_classes)))
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Test Set Confusion Matrix (excluding background)')
    wandb.log({"Test Confusion Matrix": wandb.Image(plt)})
    plt.close()

    wandb.finish()

if __name__ == "__main__":
    train()
