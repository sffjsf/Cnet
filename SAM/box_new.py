import numpy as np
import torch
import cv2
import os
import sys
import glob
from tqdm import tqdm
sys.path.append("..")
from segment_anything import sam_model_registry, SamPredictor

# --- 配置路径 ---
input_dir = '/home/zzx/USOD/A2S-USOD-main/dataset/DUTS-TR/images'
base_output_dir = '/home/zzx/USOD/other' 
bbox_dir = '/home/zzx/USOD/other/my_test_f'
sam_checkpoint = "/home/zzx/USOD/segment-anything-main/sam_vit_h_4b8939.pth"
model_type = "vit_h"
device = "cuda"

# 创建三个输出子文件夹：f1(最高分), f2, f3
sub_dirs = ['seg_f1', 'seg_f2', 'seg_f3']
output_paths = {d: os.path.join(base_output_dir, d) for d in sub_dirs}
for p in output_paths.values():
    os.makedirs(p, exist_ok=True)

def txt_to_bbox_list(txt_file_path):
    bbox_list = []
    try:
        with open(txt_file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        for line in lines:
            cleaned_line = line.strip()
            if not cleaned_line: continue
            processed = cleaned_line.replace('[', '').replace(']', '').replace(',', '').strip()
            num_strings = [s for s in processed.split(' ') if s]
            if len(num_strings) == 4:
                bbox_list.append(list(map(int, num_strings)))
    except: pass
    return bbox_list

# --- 初始化模型 ---
sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)
predictor = SamPredictor(sam)

image_paths = []
for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
    image_paths.extend(glob.glob(os.path.join(input_dir, ext)))

print(f"找到 {len(image_paths)} 张图片，开始处理...")

for img_path in tqdm(image_paths, desc="处理进度"):
    img_name = os.path.splitext(os.path.basename(img_path))[0]
    bbox_path = os.path.join(bbox_dir, f"{img_name}_bboxes.txt")
    raw_content = txt_to_bbox_list(bbox_path)
    
    if not raw_content:
        continue

    image = cv2.imread(img_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    predictor.set_image(image_rgb)
    h, w = image_rgb.shape[:2]

    # --- 情况 A: 多个边界框 ---
    if len(raw_content) > 1:
        input_boxes = torch.tensor(raw_content, device=predictor.device)
        transformed_boxes = predictor.transform.apply_boxes_torch(input_boxes, (h, w))
        
        # predict_torch 返回 (N, 3, H, W) 和 (N, 3)
        masks, scores, _ = predictor.predict_torch(
            point_coords=None, point_labels=None,
            boxes=transformed_boxes, multimask_output=True
        )
        
        # 对每个 box 的 3 个结果按 score 排序
        # scores 形状 (N, 3)，sort 返回排序后的值和索引
        sorted_scores_idx = torch.argsort(scores, dim=1, descending=True) # (N, 3)

        # 初始化三个合并层
        final_masks = [np.zeros((h, w), dtype=np.uint8) for _ in range(3)]

        for box_idx in range(len(raw_content)):
            for rank in range(3):
                # 获取该 box 排名第 rank 的 mask 索引
                best_idx = sorted_scores_idx[box_idx, rank]
                mask_np = masks[box_idx, best_idx].cpu().numpy()
                # 并集操作
                final_masks[rank] = np.logical_or(final_masks[rank], mask_np)

        # 保存三个等级的并集结果
        for i, m in enumerate(final_masks):
            save_img = (m * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(output_paths[f'seg_f{i+1}'], f"{img_name}.png"), save_img)

    # --- 情况 B: 单个边界框 ---
    else:
        input_box = np.array(raw_content[0])
        # predict 返回 (3, H, W) 和 (3,)
        masks, scores, _ = predictor.predict(
            point_coords=None, point_labels=None,
            box=input_box[None, :], multimask_output=True
        )
        
        # 根据分数排序索引
        idx = np.argsort(scores)[::-1] # 从大到小索引
        
        for rank in range(3):
            mask_uint8 = (masks[idx[rank]] * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(output_paths[f'seg_f{rank+1}'], f"{img_name}.png"), mask_uint8)

print("全部处理完成！")