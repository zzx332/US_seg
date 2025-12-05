"""
从超声序列图像中提取有标签的slice并保存为2D图像

功能：
1. 加载超声序列图像（3D或4D）
2. 加载对应的mask（3D）
3. 找到mask中有标签的slice
4. 提取对应的超声图像slice
5. 保存为2D图像（PNG格式）
"""

import os
import argparse
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional
import SimpleITK as sitk
from PIL import Image


def load_image(image_path: str) -> Tuple[np.ndarray, dict]:
    """
    加载医学图像文件
    
    Args:
        image_path: 图像文件路径
        
    Returns:
        image_array: numpy数组，形状为 (z, y, x) 或 (c, z, y, x)
        properties: 包含图像属性的字典
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图像文件不存在: {image_path}")
    
    itk_image = sitk.ReadImage(image_path)
    npy_image = sitk.GetArrayFromImage(itk_image)
    
    properties = {
        'spacing': itk_image.GetSpacing(),
        'origin': itk_image.GetOrigin(),
        'direction': itk_image.GetDirection(),
        'shape': npy_image.shape
    }
    
    return npy_image, properties


def find_labeled_slices(mask: np.ndarray, axis: int = 0, min_label_pixels: int = 1) -> List[int]:
    """
    找到mask中有标签的slice索引
    
    Args:
        mask: mask数组，形状为 (z, y, x)
        axis: 沿着哪个轴查找slice，默认为0（z轴）
        min_label_pixels: 每个slice中至少需要有多少个标签像素才认为该slice有标签
        
    Returns:
        labeled_slice_indices: 有标签的slice索引列表
    """
    if mask.ndim != 3:
        raise ValueError(f"mask必须是3D数组，当前维度: {mask.ndim}")
    
    labeled_slices = []
    
    # 沿着指定轴遍历每个slice
    for i in range(mask.shape[axis]):
        if axis == 0:
            slice_data = mask[i, :, :]
        elif axis == 1:
            slice_data = mask[:, i, :]
        elif axis == 2:
            slice_data = mask[:, :, i]
        else:
            raise ValueError(f"axis必须是0, 1或2，当前值: {axis}")
        
        # 检查该slice是否有非零标签
        if np.count_nonzero(slice_data) >= min_label_pixels:
            labeled_slices.append(i)
    
    return labeled_slices

def extract_labeled_slices(
    us_image_path: str,
    mask_path: str,
    output_dir: str,
    axis: int = 0,
    min_label_pixels: int = 1,
    prefix: Optional[str] = None,
    file_name: Optional[str] = None,
) -> None:
    """
    从超声序列中提取有标签的slice并保存为2D图像
    
    Args:
        us_image_path: 超声序列图像路径
        mask_path: mask文件路径
        output_dir: 输出目录
        axis: 沿着哪个轴提取slice，默认为0（z轴）
        min_label_pixels: 每个slice中至少需要有多少个标签像素
        normalize_method: 图像归一化方法，'minmax'或'percentile'
        save_mask_overlay: 是否同时保存mask叠加图像
        prefix: 输出文件名前缀，如果为None则使用输入文件名
    """
    print(f"加载超声图像: {us_image_path}")
    us_image, us_props = load_image(us_image_path)
    
    print(f"加载mask: {mask_path}")
    mask, mask_props = load_image(mask_path)
    
    # 检查图像和mask的维度
    if us_image.ndim == 4:
        # 4D图像，取第一个通道或所有通道的平均值
        print("检测到4D图像，使用第一个通道")
        us_image = us_image[0]
    elif us_image.ndim == 2:
        print("警告: 输入是2D图像，无法提取slice")
        return
    
    # 确保mask是3D
    if mask.ndim != 3:
        raise ValueError(f"mask必须是3D数组，当前形状: {mask.shape}")
    
    # 检查图像和mask的空间维度是否匹配
    if us_image.shape != mask.shape:
        raise ValueError(
            f"图像和mask的空间维度不匹配: "
            f"图像形状 {us_image.shape}, mask形状 {mask.shape}"
        )
    
    # 找到有标签的slice
    print(f"查找有标签的slice (axis={axis}, min_pixels={min_label_pixels})...")
    labeled_slices = find_labeled_slices(mask, axis=axis, min_label_pixels=min_label_pixels)
    
    if len(labeled_slices) == 0:
        print("警告: 未找到有标签的slice")
        return
    
    print(f"找到 {len(labeled_slices)} 个有标签的slice: {labeled_slices}")
    img_output_dir = os.path.join(output_dir, "image")
    mask_output_dir = os.path.join(output_dir, "label")
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(img_output_dir, exist_ok=True)
    os.makedirs(mask_output_dir, exist_ok=True)
    # 生成文件名前缀
    if prefix is None:
        us_basename = Path(us_image_path).stem
        if us_basename.endswith('.nii'):
            us_basename = Path(us_basename).stem
        prefix = us_basename
    
    # 提取并保存每个有标签的slice
    for slice_idx in labeled_slices:
        # 提取图像slice
        if axis == 0:
            image_slice = us_image[slice_idx, :, :]
            mask_slice = mask[slice_idx, :, :]
        elif axis == 1:
            image_slice = us_image[:, slice_idx, :]
            mask_slice = mask[:, slice_idx, :]
        elif axis == 2:
            image_slice = us_image[:, :, slice_idx]
            mask_slice = mask[:, :, slice_idx]
        
        # 保存图像
        slice_img = sitk.GetImageFromArray(image_slice)
        slice_img.SetDirection((-1,0,0,-1))
        mask_img = sitk.GetImageFromArray(mask_slice)
        mask_img.SetDirection((-1,0,0,-1))
        save_file_name = f"{prefix}_slice_{file_name}_{slice_idx:04d}.nii.gz"
        sitk.WriteImage(slice_img, os.path.join(img_output_dir, save_file_name))
        sitk.WriteImage(mask_img, os.path.join(mask_output_dir, save_file_name))
        print(f"保存: {os.path.join(img_output_dir, save_file_name)}")
        print(f"保存: {os.path.join(mask_output_dir, save_file_name)}")
        

    
    print(f"\n完成! 共提取 {len(labeled_slices)} 个slice到目录: {output_dir}")





if __name__ == '__main__':
    path = r'D:\dataset\US\CardiacUDC\cardiacUDC_dataset'
    output_path = r'D:\dataset\US\CardiacUDC\cardiacUDC_slices'
    # for i in range(30, 31):
    #     extract_labeled_slices(
    #         f'{path}/{i:03d}_r_image.nii.gz',
    #         f'{path}/{i:03d}_r_label.nii.gz',
    #         r"D:\dataset\US\EchoCP_slices\r",
    #         axis=0,
    #         min_label_pixels=1
    #     )
    for file in os.listdir(path):
        if not file.startswith("Site_R_73") and file.startswith("Site"):
            subject_path = os.path.join(path, file)
            for sub_file in os.listdir(subject_path):
                if sub_file.endswith("_image.nii.gz"):
                    extract_labeled_slices(
                        os.path.join(subject_path, sub_file),
                        os.path.join(subject_path, sub_file.replace("_image.nii.gz", "_label.nii.gz")),
                        os.path.join(output_path),
                        axis=0,
                        min_label_pixels=1,
                        file_name=file
                    )