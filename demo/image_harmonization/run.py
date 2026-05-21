import os
import sys
import argparse
import numpy as np
from tqdm import tqdm
from PIL import Image
import torch
import cv2
import torchvision.transforms.functional as tf
# 新增：导入时间模块
import time

# ===================== 【环境路径配置】 =====================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.insert(0, project_root)

try:
    from src import model
except Exception as e:
    print(f"❌ 导入失败: {e}")
    exit(1)


def match_luminance_and_blackpoint(harmonized, original):
    """
    光影与黑阶对齐：强制调整亮度使人像融入环境，同时防止暗部发灰。
    """
    h_rgb = harmonized.astype(np.uint8)
    o_rgb = original.astype(np.uint8)
    h_lab = cv2.cvtColor(h_rgb, cv2.COLOR_RGB2LAB)
    o_lab = cv2.cvtColor(o_rgb, cv2.COLOR_RGB2LAB)
    result_lab = o_lab.copy()
    # 权重 0.8 保证光影符合背景，0.2 保留皮肤质感
    result_lab[:, :, 0] = cv2.addWeighted(h_lab[:, :, 0], 0.8, o_lab[:, :, 0], 0.2, 0)
    rgb_output = cv2.cvtColor(result_lab, cv2.COLOR_LAB2RGB).astype(np.float32)
    # 压暗极暗部，使黑衣服/头发与走廊阴影深度对齐
    rgb_output = np.where(rgb_output < 45, rgb_output * 0.85, rgb_output)
    return np.clip(rgb_output, 0, 255).astype(np.uint8)


def generate_layered_shadow(mask_np):
    """
    回归物理的分层阴影设计：
    1. 接触阴影：紧贴脚底，黑度高，范围小。
    2. 环境阴影：全身背光侧，极度模糊，模拟空间遮挡。
    """
    # 【层1：接触阴影】解决浮空感
    kernel_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    c_mask = cv2.dilate(mask_np, kernel_c, iterations=1)
    c_shadow = cv2.GaussianBlur(c_mask, (11, 11), 0).astype(np.float32) / 255.0
    c_shadow = np.roll(c_shadow, 4, axis=0)  # 垂直下沉
    c_shadow = np.roll(c_shadow, 2, axis=1)  # 随左侧光略微向右

    # 【层2：环境漫反射阴影】模拟人在白墙前的自然投影
    # 使用超大模糊半径消除轮廓感
    a_shadow = cv2.GaussianBlur(mask_np, (151, 151), 0).astype(np.float32) / 255.0
    # 阴影向右下角柔和扩散
    a_shadow = np.roll(a_shadow, 20, axis=0)
    a_shadow = np.roll(a_shadow, 40, axis=1)

    # 复合：接触阴影权重 0.6，环境投影权重 0.15（极淡，若隐若现）
    return np.maximum(c_shadow * 0.6, a_shadow * 0.15)


def apply_light_bleeding(fg, bg, mask_alpha):
    """
    溢光仿真：解决 ValueError，处理维度不匹配问题。
    """
    # 确保 mask_alpha 是 (H, W) 形状进行高斯模糊
    mask_2d = np.squeeze(mask_alpha)
    blur_mask = cv2.GaussianBlur(mask_2d, (15, 15), 0)

    # 重新增加维度以便与 (H, W, 3) 运算
    edge = (blur_mask - mask_2d)[:, :, np.newaxis]
    edge = np.clip(edge, 0, 1)

    # 提取背景亮度，让高光溢出到人物边缘
    bg_gray = cv2.cvtColor(bg.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    _, bright = cv2.threshold(bg_gray, 210, 255, cv2.THRESH_BINARY)
    bright_blur = cv2.GaussianBlur(bright, (31, 31), 0).astype(np.float32) / 255.0

    bleeding = edge * bright_blur[:, :, np.newaxis] * 0.3
    return np.clip(fg * (1.0 - bleeding) + bg * bleeding, 0, 255)


if __name__ == '__main__':
    default_example_path = os.path.join(project_root, "demo/image_harmonization/example")
    default_pretrained = os.path.join(project_root, "pretrained/harmonizer.pth")
    parser = argparse.ArgumentParser()
    parser.add_argument('--example-path', type=str, default=default_example_path)
    parser.add_argument('--pretrained', type=str, default=default_pretrained)
    args = parser.parse_args()

    out_dir = os.path.join(args.example_path, 'final_natural_results')
    os.makedirs(out_dir, exist_ok=True)

    harmonizer = model.Harmonizer()
    harmonizer.load_state_dict(torch.load(args.pretrained, map_location='cpu'), strict=True)
    harmonizer.eval()

    comp_dir = os.path.join(args.example_path, 'composite')
    examples = [f for f in os.listdir(comp_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    # 新增：存储所有图片的处理时间
    process_times = {}

    for example in tqdm(examples):
        # 新增：记录单张图片处理开始时间
        start_time = time.time()

        comp_img = Image.open(os.path.join(comp_dir, example)).convert('RGB')
        mask_raw = Image.open(os.path.join(args.example_path, 'mask', example)).convert('L')
        mask_np = np.array(mask_raw).astype(np.uint8)

        # 1. 边缘精修：拒绝虚假模糊，保持光学锐利
        smooth_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask_refined_np = cv2.morphologyEx(mask_np, cv2.MORPH_OPEN, smooth_k)
        mask_refined_np = cv2.GaussianBlur(mask_refined_np, (3, 3), 0)

        # 2. 模型推理
        comp_t = tf.to_tensor(comp_img)[None, ...]
        mask_t = tf.to_tensor(Image.fromarray(mask_refined_np))[None, ...]
        with torch.no_grad():
            args_pred = harmonizer.predict_arguments(comp_t, mask_t)
            harmonized = harmonizer.restore_image(comp_t, mask_t, args_pred)[-1]

        h_np = np.transpose(harmonized[0].numpy(), (1, 2, 0)) * 255
        c_np = np.array(comp_img).astype(np.float32)

        # 3. 色彩与黑阶校正
        fg_matched = match_luminance_and_blackpoint(h_np, c_np)

        # 4. 生成自然分层阴影
        shadow_map = generate_layered_shadow(mask_np)
        bg_shadowed = c_np * (1.0 - shadow_map[..., np.newaxis])

        # 5. 溢光处理与合成
        alpha = (mask_refined_np.astype(np.float32) / 255.0)[:, :, np.newaxis]
        fg_final = apply_light_bleeding(fg_matched.astype(np.float32), bg_shadowed, alpha)

        output = fg_final * alpha + bg_shadowed * (1.0 - alpha)

        # 6. ISO 100 微量噪点统一质感
        noise = np.random.normal(0, 0.4, output.shape)
        Image.fromarray(np.clip(output + noise, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, example))

        # 新增：计算单张图片处理耗时（保留4位小数）
        elapsed_time = round(time.time() - start_time, 4)
        process_times[example] = elapsed_time
        # 可选：实时打印单张图片耗时
        # print(f"\n📸 {example} 处理耗时: {elapsed_time} 秒")

    # 新增：打印所有图片的处理时间汇总
    print("\n📊 每张图片处理耗时汇总：")
    for img_name, cost_time in process_times.items():
        print(f"   {img_name}: {cost_time} 秒")

    # 新增：计算并打印平均耗时
    avg_time = round(np.mean(list(process_times.values())), 4)
    print(f"\n📈 平均处理耗时: {avg_time} 秒/张")

print(f"✅ 处理完成，结果已存至: {out_dir}")