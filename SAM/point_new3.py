import os
import cv2
import numpy as np
import torch
from tqdm import tqdm
from segment_anything import sam_model_registry, SamPredictor

# --- 路径配置 ---
ACTIVATION_MAP_DIR = "/home/zzx/USOD/A2S-v2-main/result/a2s/resnet/base/c_DUTS-TR/final"
ORIGINAL_IMAGE_DIR = "/home/zzx/USOD/A2S-USOD-main/dataset/DUTS-TR/images"
BASE_SAVE_DIR = "/home/zzx/USOD/other"

# --- SAM 模型配置 ---
SAM_CHECKPOINT = "/home/zzx/USOD/segment-anything-main/sam_vit_h_4b8939.pth"
MODEL_TYPE = "vit_h"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- 论文超参数 ---
ETA_MAX = 0.4
ETA_MIN = 0
GRID_N = 4

# --- 初始化环境：创建三个子目录 ---
sub_dirs = ['sseg_point_results1', 'sseg_point_results2', 'sseg_point_results3']
output_paths = {d: os.path.join(BASE_SAVE_DIR, d) for d in sub_dirs}
for p in output_paths.values():
    os.makedirs(p, exist_ok=True)

sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT).to(device=DEVICE)
predictor = SamPredictor(sam)

def generate_point_prompts(activation_map):
    h, w = activation_map.shape
    point_coords = []
    point_labels = []

    # 1. 全局视角
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(activation_map)
    point_coords.append(max_loc) 
    point_labels.append(1)
    point_coords.append(min_loc)
    point_labels.append(0)

    # 2. 局部视角
    grid_h, grid_w = h // GRID_N, w // GRID_N
    for i in range(GRID_N):
        for j in range(GRID_N):
            cx, cy = j * grid_w + grid_w // 2, i * grid_h + grid_h // 2
            if cx >= w or cy >= h: continue
            pixel_val = activation_map[cy, cx]

            if pixel_val >= ETA_MAX:
                point_coords.append([cx, cy])
                point_labels.append(1)
            elif pixel_val <= ETA_MIN:
                point_coords.append([cx, cy])
                point_labels.append(0)
    
    return np.array(point_coords), np.array(point_labels)

def process_all_images():
    files = [f for f in os.listdir(ACTIVATION_MAP_DIR) if f.endswith('.png')]
    print(f"找到 {len(files)} 张图片，开始处理...")

    for filename in tqdm(files):
        am_path = os.path.join(ACTIVATION_MAP_DIR, filename)
        am = cv2.imread(am_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        
        img_path = os.path.join(ORIGINAL_IMAGE_DIR, filename)
        if not os.path.exists(img_path):
            img_path = img_path.replace('.png', '.jpg')
            if not os.path.exists(img_path): continue

        raw_img = cv2.imread(img_path)
        raw_img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)

        coords, labels = generate_point_prompts(am)

        if len(labels) == 0:
            continue

        predictor.set_image(raw_img_rgb)
        
        # --- 核心修改：开启 multimask_output 并根据分数保存 ---
        # masks: (3, H, W), scores: (3,)
        masks, scores, _ = predictor.predict(
            point_coords=coords,
            point_labels=labels,
            multimask_output=True
        )

        # 获取分数从大到小的索引
        sorted_indices = np.argsort(scores)[::-1]

        # 依次保存前三个结果
        for rank in range(3):
            best_idx = sorted_indices[rank]
            final_mask = (masks[best_idx] * 255).astype(np.uint8)
            
            # 保存到对应的文件夹中
            save_path = os.path.join(output_paths[f'sseg_point_results{rank+1}'], filename)
            cv2.imwrite(save_path, final_mask)

if __name__ == "__main__":
    process_all_images()
    print("处理完成！结果已按分数顺序分保在三个目录中。")