import cv2
import numpy as np
import os
import glob
from PIL import Image

def generate_bboxes_from_saliency(saliency_path, output_dir, output_dir_1, expansion=5, area_threshold=80):
    """
    从显著性预测图生成前景边界框（带向外扩散功能），并输出带框图片
    
    参数:
        saliency_path: 显著性预测图的路径
        output_dir: 输出带边界框图片的目录
        output_dir_1: 输出边界框坐标文件的目录
        expansion: 边界框向外扩散的像素数，默认5像素
        area_threshold: 面积阈值，用于过滤小区域，默认80
    """
    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(output_dir_1, exist_ok=True)
    
    # 读取显著性预测图
    saliency_img = cv2.imread(saliency_path, cv2.IMREAD_GRAYSCALE)
    if saliency_img is None:
        print(f"警告: 无法读取显著性预测图: {saliency_path}")
        return []
    
    # 对显著性图进行阈值处理，提取前景区域
    _, binary_mask = cv2.threshold(saliency_img, 127, 255, cv2.THRESH_BINARY)
    
    # 查找连通组件（处理间断的前景区域）
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    
    # 存储所有可能的边界框坐标 (x1, y1, x2, y2)
    all_bboxes = []
    # 存储面积大于阈值的边界框
    large_bboxes = []
    
    # # 读取原图用于绘制边界框
    # img_dir = os.path.dirname(saliency_path).replace("segmentations", "images")
    img_name = os.path.basename(saliency_path)
    # img_path = os.path.join(img_dir, img_name)
    
    # # 如果原图不存在，使用显著性图的彩色版本作为底图
    # if os.path.exists(img_path):
    #     output_img = cv2.imread(img_path)
    # else:
    output_img = cv2.cvtColor(saliency_img, cv2.COLOR_GRAY2BGR)
    
    # 获取图像尺寸，用于限制边界框范围
    height, width = output_img.shape[:2]
    
    # 遍历所有连通组件（跳过背景，从1开始）
    for i in range(1, num_labels):
        # 获取连通组件的统计信息
        x, y, w, h, area = stats[i]
        
        # 计算边界框坐标并向外扩散一定像素
        x1 = max(0, x - expansion)
        y1 = max(0, y - expansion)
        x2 = min(width, x + w + expansion)
        y2 = min(height, y + h + expansion)
        
        # 保存所有边界框
        all_bboxes.append([x1, y1, x2, y2, area])  # 额外保存面积用于判断
        
        # 同时收集面积大于阈值的边界框
        if area > area_threshold:
            large_bboxes.append([x1, y1, x2, y2])
    
    # 应用新策略：如果没有面积大于阈值的框，则使用所有框
    if len(large_bboxes) > 0:
        bboxes = large_bboxes
        used_threshold = True
    else:
        # 提取所有框的坐标（排除面积信息）
        bboxes = [bbox[:4] for bbox in all_bboxes]
        used_threshold = False
        # 新增策略：如果仍然没有框，则在中心创建一个100像素的正方形框
    if len(bboxes) == 0:
        # 计算100像素正方形的边长（10x10=100）
        side_length = int(np.sqrt(100))
        half_side = side_length // 2
        
        # 计算中心位置
        center_x, center_y = width // 2, height // 2
        
        # 计算边界框坐标，确保不超出图像边界
        x1 = max(0, center_x - half_side)
        y1 = max(0, center_y - half_side)
        x2 = min(width, center_x + half_side)
        y2 = min(height, center_y + half_side)
        
        # 添加默认框
        bboxes = [[x1, y1, x2, y2]]
        print(f"注意: {img_name} 中未检测到任何区域，已在中心添加默认框")
    # 在输出图像上绘制最终选择的边界框
    for bbox in bboxes:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(output_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # 记录处理信息
    if not used_threshold:
        print(f"注意: {img_name} 中未检测到面积大于{area_threshold}的区域，已保留所有检测到的区域")
    
    # 保存边界框坐标到文件
    bbox_filename = os.path.splitext(img_name)[0] + "_bboxes.txt"
    bbox_path = os.path.join(output_dir_1, bbox_filename)
    with open(bbox_path, "w") as f:
        if len(bboxes) == 1:
            for bbox in bboxes:
                f.write(f"{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}\n")
        else:
            for bbox in bboxes:
                f.write(f"[{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}],\n")
        if len(bboxes)==0:
            f.write(f"[{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}],\n")
    
    # 保存带边界框的图片
    output_img_filename = os.path.splitext(img_name)[0] + "_with_bboxes.png"
    output_img_path = os.path.join(output_dir, output_img_filename)
    cv2.imwrite(output_img_path, output_img)
    
    return bboxes

def batch_process_png_files(input_dir, output_dir, output_dir_1, expansion=5, area_threshold=80):
    """
    批量处理文件夹中所有PNG图片
    
    参数:
        input_dir: 包含PNG图片的文件夹路径
        output_dir: 输出带边界框图片的目录
        output_dir_1: 输出边界框坐标文件的目录
        expansion: 边界框向外扩散的像素数，默认5像素
        area_threshold: 面积阈值，用于过滤小区域，默认80
    """
    # 获取文件夹中所有PNG文件的路径
    png_files = glob.glob(os.path.join(input_dir, "*.png"))
    
    if not png_files:
        print(f"警告: 在 {input_dir} 中未找到任何PNG文件")
        return
    
    print(f"找到 {len(png_files)} 个PNG文件，开始处理...")
    
    # 遍历并处理每个PNG文件
    for i, file_path in enumerate(png_files, 1):
        print(f"处理第 {i}/{len(png_files)} 个文件: {os.path.basename(file_path)}")
        generate_bboxes_from_saliency(file_path, output_dir, output_dir_1, expansion, area_threshold)
    
    print("所有文件处理完成!")

if __name__ == "__main__":
    # 输入文件夹路径（包含所有要处理的PNG图片）
    input_directory = "/home/zzx/USOD/A2S-USOD-main/dataset/DUTS-TR/New_Folder"
    
    # 输出目录
    output_directory = "/home/zzx/USOD/other/my_segmentation_f"
    output_directory_1 = "/home/zzx/USOD/other/my_test_f"
    
    # 边界框向外扩散的像素数
    expansion_pixels = 5
    
    # 面积阈值，可根据需要调整
    area_threshold = 100
    
    # 批量处理所有PNG文件
    batch_process_png_files(input_directory, output_directory, output_directory_1, 
                           expansion=expansion_pixels, area_threshold=area_threshold)
