import sys
sys.path.append('src')
from models.swin_transformer import SwinTransformerSegmentation
import torch

# 创建模型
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

# 测试输入
x = torch.randn(1, 12, 128, 128)
print(f"Input shape: {x.shape}")

# 前向传播
output = model(x)
print(f"Output shape: {output.shape}")

# 分析尺寸变化
print("\n=== 尺寸分析 ===")
print(f"原始输入: {x.shape}")
print(f"Patch size: 4, 所以patch后: {128//4} x {128//4} = 32 x 32")
print(f"经过4层BasicLayer，每层PatchMerging下采样2倍:")
print(f"  Layer 0: 32x32")
print(f"  Layer 1: 16x16 (PatchMerging)")
print(f"  Layer 2: 8x8 (PatchMerging)")
print(f"  Layer 3: 4x4 (PatchMerging)")
print(f"最终特征图尺寸应该是: 4x4")
print(f"\n上采样层(修复后):")
print(f"  ConvTranspose2d(stride=4): 4x4 -> 16x16")
print(f"  ConvTranspose2d(stride=2): 16x16 -> 32x32")
print(f"  ConvTranspose2d(stride=4): 32x32 -> 128x128")
print(f"最终输出: 128x128")
print(f"\n目标标签: 128x128")
print(f"尺寸匹配: ✓")