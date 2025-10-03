# SAR图像分割项目

基于深度学习的SAR（合成孔径雷达）图像语义分割项目，使用Swin Transformer等先进模型实现高精度的图像分割。

## 项目概述

本项目专注于SAR图像的语义分割任务，通过深度学习技术自动识别和分割SAR图像中的不同地物类型。项目支持多种先进的分割模型，并提供完整的训练、验证和测试流程。

## 主要特性

- 🚀 **多模型支持**: 集成Swin Transformer、UNet、DeepLabV3、FCN、SegNet等多种分割模型
- 📊 **完整评估**: 提供OA、mIoU、F1-Score、Kappa系数等多种评估指标
- 🎯 **智能损失函数**: 支持带权重的交叉熵损失，处理类别不平衡问题
- 📈 **实验跟踪**: 集成WandB进行实验管理和可视化
- 🔄 **数据增强**: 支持多种数据增强技术提升模型泛化能力
- 💾 **模型管理**: 自动保存最佳模型并支持断点续训

## 项目结构

```
SARproject/
├── src/
│   ├── data/              # 数据处理模块
│   ├── models/            # 模型定义
│   │   ├── model.py       # 主要模型架构
│   │   └── losses.py      # 损失函数
│   ├── training/          # 训练模块
│   │   └── train.py       # 训练脚本
│   ├── evaluation/        # 评估模块
│   └── utils/             # 工具函数
├── dataset/               # 数据集目录
│   ├── sar/              # SAR图像
│   └── label/            # 标签图像
├── notebooks/            # Jupyter笔记本
├── scripts/              # 辅助脚本
├── logs/                 # 训练日志
└── best_model/           # 最佳模型保存
```

## 环境要求

- Python 3.8+
- PyTorch 1.9.0+
- CUDA 11.0+ (推荐使用GPU训练)

## 安装说明

1. 克隆项目：
```bash
git clone https://github.com/yourusername/SARproject.git
cd SARproject
```

2. 安装依赖：
```bash
pip install -r requirements.txt
```

3. 配置WandB（可选）：
```bash
wandb login
```

## 数据准备

1. 将SAR图像放置在 `dataset/sar/` 目录下
2. 将对应的标签图像放置在 `dataset/label/` 目录下
3. 确保图像文件名对应（如：00000.tif 对应 00000.tif）

## 使用方法

### 训练模型

```bash
# 直接运行训练脚本
python src/training/train.py

# 或从项目根目录运行
cd SARproject
python src/training/train.py
```

### 训练配置

主要训练参数可在 `train.py` 中修改：

- `epochs`: 训练轮数 (默认: 100)
- `batch_size`: 批次大小 (默认: 8)
- `lr`: 学习率 (默认: 0.001)
- `model`: 模型类型 (默认: "swin")
- `num_classes`: 类别数 (默认: 6)
- `val_split`: 验证集比例 (默认: 0.2)

### 模型选择

支持的模型类型：
- `swin`: Swin Transformer (默认)
- `unet`: U-Net
- `deeplabv3`: DeepLabV3
- `fcn`: FCN
- `segnet`: SegNet

## 实验监控

项目集成了WandB进行实验跟踪，训练过程中会自动记录：
- 训练和验证损失
- 各种评估指标（OA、mIoU、F1、Kappa）
- 预测结果可视化
- 混淆矩阵
- 模型参数

## 评估指标

- **Overall Accuracy (OA)**: 总体精度
- **mean Intersection over Union (mIoU)**: 平均交并比
- **F1-Score**: F1分数
- **Kappa Coefficient**: Kappa系数
- **Confusion Matrix**: 混淆矩阵

## 技术亮点

1. **先进架构**: 采用Swin Transformer作为主要分割模型，具有优秀的长距离依赖建模能力
2. **智能损失**: 实现带权重的交叉熵损失函数，有效处理类别不平衡问题
3. **完整流程**: 提供从数据预处理到模型评估的完整深度学习流程
4. **实验管理**: 集成WandB实现实验跟踪和结果可视化
5. **模型保存**: 自动保存最佳模型并支持模型版本管理

## 性能优化

- 支持混合精度训练
- 自动学习率调度
- 梯度裁剪防止梯度爆炸
- 数据并行处理

## 贡献指南

欢迎提交Issue和Pull Request来改进项目！

## 许可证

本项目采用MIT许可证，详见LICENSE文件。

## 联系方式

如有问题或建议，请通过以下方式联系：
- 提交GitHub Issue
- 发送邮件至：[your-email@example.com]

## 致谢

感谢所有为本项目做出贡献的开发者和研究人员。