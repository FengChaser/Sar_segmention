import os
import shutil
import numpy as np
from osgeo import gdal
from tqdm import tqdm

# 参数设置
data_path = r'../S1_Stack_Spk.tif'       # SAR多通道图像路径（16通道，取前12个）
label_path = r'../biaoqian.tif'    # 标签图像路径（单通道，0=背景，1-11=11种农作物）

# 检查文件是否存在，如果不存在则使用项目根目录路径
if not os.path.exists(data_path):
    data_path = r'S1_Stack_Spk.tif'
if not os.path.exists(label_path):
    label_path = r'biaoqian.tif'
save_dir = r'dataset'                  # 保存路径
grid_size = 128                        # 裁剪大小（128x128）

# 初始化保存路径
if os.path.exists(save_dir):
    shutil.rmtree(save_dir)
os.makedirs(os.path.join(save_dir, 'sar'))
os.makedirs(os.path.join(save_dir, 'label'))

# 保存图像为tif
def save_tif(path, array, width, height, band_count, dtype=gdal.GDT_Float32):
    driver = gdal.GetDriverByName('GTiff')
    dataset = driver.Create(path, width, height, band_count, dtype)
    for i in range(band_count):
        dataset.GetRasterBand(i + 1).WriteArray(array[i])
    dataset.FlushCache()
    del dataset

# 读取影像数据
data_ds = gdal.Open(data_path)
label_ds = gdal.Open(label_path)

# 获取宽高
width = data_ds.RasterXSize
height = data_ds.RasterYSize

# 读取数组（SAR为16通道，取前12通道用于农作物分类）
data = data_ds.ReadAsArray()[:12]  # (12, H, W) - 从16波段中取前12个
label = label_ds.ReadAsArray()     # (H, W) - 0=背景，1-11=11种农作物类别

# 裁剪
count = 0
skipped_background = 0
skipped_edge = 0
print("开始裁剪数据...")

# 使用滑动窗口，包括边缘处理
for i in tqdm(range(0, height, grid_size)):
    for j in range(0, width, grid_size):
        # 计算实际裁剪区域
        end_i = min(i + grid_size, height)
        end_j = min(j + grid_size, width)
        
        # 检查是否为完整的128x128块
        actual_height = end_i - i
        actual_width = end_j - j
        
        # 如果不足128x128，跳过边缘块（可选择填充或跳过）
        if actual_height < grid_size or actual_width < grid_size:
            skipped_edge += 1
            continue
            
        data_patch = data[:, i:end_i, j:end_j]
        label_patch = label[i:end_i, j:end_j]
        
        # 数据质量检查
        # 1. 跳过全背景区域（标签全为0）
        if np.all(label_patch == 0):
            skipped_background += 1
            continue
        
        # 2. 检查是否有足够的有效农作物像素（至少5%非背景）
        non_background_ratio = np.sum(label_patch > 0) / (grid_size * grid_size)
        if non_background_ratio < 0.05:
            skipped_background += 1
            continue
            
        # 3. 检查SAR数据是否有异常值
        if np.any(np.isnan(data_patch)) or np.any(np.isinf(data_patch)):
            continue
        
        # 保存路径
        sar_path = os.path.join(save_dir, 'sar', f'{count:05d}.tif')
        label_path_out = os.path.join(save_dir, 'label', f'{count:05d}.tif')

        # 保存
        save_tif(sar_path, data_patch, grid_size, grid_size, data_patch.shape[0], dtype=gdal.GDT_Float32)
        save_tif(label_path_out, label_patch[np.newaxis, :, :], grid_size, grid_size, 1, dtype=gdal.GDT_Byte)

        count += 1

print("数据集制作完成！")
print(f"总共生成有效样本数: {count}")
print(f"跳过的背景区域数: {skipped_background}")
print(f"跳过的边缘不完整区域数: {skipped_edge}")
total_windows = (height // grid_size) * (width // grid_size)
if total_windows > 0:
    print(f"有效样本率: {count / total_windows:.2f}")
else:
    print("有效样本率: N/A")
print("背景样本保留率: 0%（不保留背景样本，仅用于农作物分类）")
