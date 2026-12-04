# SAM 点标签 / 框标签生成方法（每类三组）

本目录只保留**自己写的生成脚本**，不含 `segment-anything-main` 官方文件，也不含 IoU / BCE / MAE 筛选与评估脚本。

## 1. 环境准备

- conda 环境：`/home/zzx/miniconda3/envs/usod`（Python 3.10，PyTorch 2.7.1+cu118，CUDA 11.8）
- 依赖：OpenCV、NumPy、**tqdm**。`usod` 环境当前缺少 tqdm，先安装：

```bash
/home/zzx/miniconda3/envs/usod/bin/python -m pip install tqdm
```

- SAM 官方代码（**未复制到本目录**）：`/home/zzx/USOD/segment-anything-main`
- SAM 权重：`/home/zzx/USOD/segment-anything-main/sam_vit_h_4b8939.pth`（ViT-H）

因为脚本里 `from segment_anything import ...`，运行前必须设置：

```bash
export PYTHONPATH=/home/zzx/USOD/segment-anything-main:$PYTHONPATH
```

## 2. 文件清单与流程

### A. 框标签三组：`seg_f1` / `seg_f2` / `seg_f3`

分两步：先从显著性图生成框提示，再用 SAM 生成三组掩码。

**Step 1：`test_pici.py`（生成框提示）**

- 输入显著性图：`/home/zzx/USOD/A2S-USOD-main/dataset/DUTS-TR/New_Folder/*.png`
- 输出框坐标 txt：`/home/zzx/USOD/other/my_test_f/*_bboxes.txt`
- 输出带框图：`/home/zzx/USOD/other/my_segmentation_f/`
- 关键参数：`expansion=5`（框外扩像素），`area_threshold=100`（连通域面积阈值，无大区域时保留所有框）
- 运行：

```bash
/home/zzx/miniconda3/envs/usod/bin/python /home/zzx/USOD/Cnet/SAM/test_pici.py
```

**Step 2：`box_new.py`（SAM 框提示推理）**

- 输入图像：`/home/zzx/USOD/A2S-USOD-main/dataset/DUTS-TR/images`
- 输入框提示：`/home/zzx/USOD/other/my_test_f`
- 输出：`/home/zzx/USOD/other/seg_f1`、`seg_f2`、`seg_f3`
- 模型：`vit_h`，`multimask_output=True`；每个框按分数排序后保存 3 个结果（多框时取每组并集）
- 运行：

```bash
PYTHONPATH=/home/zzx/USOD/segment-anything-main:$PYTHONPATH \
/home/zzx/miniconda3/envs/usod/bin/python /home/zzx/USOD/Cnet/SAM/box_new.py
```

### B. 点标签三组：`sseg_point_results1` / `sseg_point_results2` / `sseg_point_results3`

只需一个脚本，点提示生成已内置。

**`point_new3.py`（点提示 + SAM 推理）**

- 输入激活图：`/home/zzx/USOD/A2S-v2-main/result/a2s/resnet/base/c_DUTS-TR/final/*.png`
- 输入原图：`/home/zzx/USOD/A2S-USOD-main/dataset/DUTS-TR/images`
- 输出：`/home/zzx/USOD/other/sseg_point_results1`、`sseg_point_results2`、`sseg_point_results3`
- 点提示策略：2 个全局点（最大值为前景、最小值为背景）+ 4×4 网格中心点；`ETA_MAX=0.4`、`ETA_MIN=0`，落在 `(0, 0.4)` 的不确定点丢弃，最多 18 点
- 模型：`vit_h`，`multimask_output=True`，按分数排序保存 3 组
- 运行：

```bash
PYTHONPATH=/home/zzx/USOD/segment-anything-main:$PYTHONPATH \
/home/zzx/miniconda3/envs/usod/bin/python /home/zzx/USOD/Cnet/SAM/point_new3.py
```

## 3. 输出说明

- `seg_f1` / `sseg_point_results1`：分数最高的第 1 组掩码
- `seg_f2` / `sseg_point_results2`：第 2 组
- `seg_f3` / `sseg_point_results3`：第 3 组
- 均为单通道二值 PNG（0 背景 / 255 前景），每个目录约 10553 张图，文件名与原图 stem 一致。

## 4. 修改数据集/路径

脚本内的输入输出路径、模型权重路径均写死在文件开头变量中，换数据集时直接修改对应变量即可：

- `test_pici.py`：`input_directory`、`output_directory`、`output_directory_1`、`expansion_pixels`、`area_threshold`
- `box_new.py`：`input_dir`、`base_output_dir`、`bbox_dir`、`sam_checkpoint`、`model_type`
- `point_new3.py`：`ACTIVATION_MAP_DIR`、`ORIGINAL_IMAGE_DIR`、`BASE_SAVE_DIR`、`SAM_CHECKPOINT`、`GRID_N`、`ETA_MAX`、`ETA_MIN`


