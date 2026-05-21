import os
import sys
import argparse
import numpy as np
from tqdm import tqdm
from PIL import Image
import torch
import cv2
import torchvision.transforms.functional as tf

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


def apply_directional_relighting(fg, mask_np):
    """
    左侧定向光模拟（Relighting）：
    因为窗户在左侧，人物右侧身体和衣服应该自然变暗，产生体积感。
    """
    h, w, _ = fg.shape
    # 创建一个从左到右（1.0 到 0.75）的渐变压暗矩阵，增强右侧背光感
    gradient = np.linspace(1.0, 0.75, w, dtype=np.float32)
    gradient_2d = np.tile(gradient, (h, 1))[..., np.newaxis]

    mask_alpha = mask_np.astype(np.float32) / 255.0
    mask_alpha_3d = mask_alpha[..., np.newaxis]

    # 只对人物区域应用渐变光照
    fg_relit = fg * (1.0 - mask_alpha_3d) + (fg * gradient_2d) * mask_alpha_3d
    return np.clip(fg_relit, 0, 255)


def generate_layered_shadow(mask_np):
    """
    【自适应物理空间投影】
    根据图像的宽(w)和高(h)动态调整算子大小，确保阴影在任何分辨率下都肉眼可见。
    """
    h, w = mask_np.shape

    # ------------------ 【层1：脚底接触阴影 (Contact Shadow)】 ------------------
    # 动态计算脚底切片高度：取图像高度的 1.2%
    feet_thickness = max(3, int(h * 0.012))
    # 确保结构元素的大小为奇数
    blur_k_feet = max(5, int(feet_thickness * 1.5) | 1)
    close_k_size = max(5, int(w * 0.01) | 1)

    kernel_edge = cv2.getStructuringElement(cv2.MORPH_RECT, (1, feet_thickness))
    # 闭运算：连接双脚中间可能存在的空隙，让脚底阴影成为一个整体
    closed_mask = cv2.morphologyEx(mask_np, cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_RECT, (close_k_size, close_k_size)))
    # 通过腐蚀相减，精准剥离出贴近地面的脚底像素
    feet_edge = cv2.subtract(closed_mask, cv2.erode(closed_mask, kernel_edge, iterations=1))

    # 接触阴影高斯模糊
    c_shadow = cv2.GaussianBlur(feet_edge, (blur_k_feet, blur_k_feet), 0).astype(np.float32) / 255.0
    # 物理微调：让脚底阴影垂直向下沉一点点，加强抓地感
    c_shadow = np.roll(c_shadow, max(1, int(feet_thickness * 0.2)), axis=0)

    # ------------------ 【层2：仿射拉伸大投影 (Directional Projection)】 ------------------
    # 动态计算投影的偏移量：根据左侧光源方向，让影子向右大幅度倾斜
    # 顶部向右位移量取宽度的 18%，下移量取高度的 2%
    shift_x = int(w * 0.18)
    shift_y = int(h * 0.02)

    src_pts = np.float32([[0, 0], [w - 1, 0], [0, h - 1]])
    dst_pts = np.float32([[shift_x, shift_y], [w - 1 + shift_x, shift_y], [0, h - 1]])
    M = cv2.getAffineTransform(src_pts, dst_pts)

    # 变换 mask 得到倾斜后的墙面投影基底
    skewed_mask = cv2.warpAffine(mask_np, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=0)

    # 环境投影需要极大的模糊半径（取宽度的 8% 且为奇数），模拟光线在空气中漫射后的羽化边缘
    blur_k_env = max(31, int(w * 0.08) | 1)
    a_shadow = cv2.GaussianBlur(skewed_mask, (blur_k_env, blur_k_env), 0).astype(np.float32) / 255.0

    # ------------------ 【层3：复合地面光影与权重增强】 ------------------
    # 接触阴影权重提高到 0.9（极深，解决浮空）；
    # 环境大投影权重提高到 0.35（肉眼可见的淡灰色影子投射在右后方墙面）
    combined_shadow = np.maximum(c_shadow * 0.90, a_shadow * 0.35)

    return combined_shadow


def apply_light_bleeding(fg, bg, mask_alpha):
    """
    溢光仿真：解决 ValueError，处理维度不匹配问题。
    """
    mask_2d = np.squeeze(mask_alpha)
    blur_mask = cv2.GaussianBlur(mask_2d, (15, 15), 0)

    edge = (blur_mask - mask_2d)[:, :, np.newaxis]
    edge = np.clip(edge, 0, 1)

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

    for example in tqdm(examples):
        comp_img = Image.open(os.path.join(comp_dir, example)).convert('RGB')
        mask_raw = Image.open(os.path.join(args.example_path, 'mask', example)).convert('L')
        mask_np = np.array(mask_raw).astype(np.uint8)

        # 1. 边缘精修
        smooth_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask_refined_np = cv2.morphologyEx(mask_np, cv2.MORPH_OPEN, smooth_k)
        mask_refined_np = cv2.GaussianBlur(mask_refined_np, (3, 3), 0)

        # 2. 模型推理
        comp_t = tf.to_tensor(comp_img)[None, ...]
        mask_t = tf.to_tensor(Image.fromarray(mask_refined_np))[None, ...]
        with torch.no_grad():
            args_pred = harmonizer.predict_arguments(comp_t, mask_t)
            # 修复位置：将原来的 [[-1]] 修正为熟悉的 [-1]
            harmonized = harmonizer.restore_image(comp_t, mask_t, args_pred)[-1]

        h_np = np.transpose(harmonized[0].numpy(), (1, 2, 0)) * 255
        c_np = np.array(comp_img).astype(np.float32)

        # 3. 色彩与黑阶校正
        fg_matched = match_luminance_and_blackpoint(h_np, c_np)

        # 3.5 定向光体积感重光照（Relighting）优化
        fg_matched = apply_directional_relighting(fg_matched, mask_refined_np)

        # 4. 生成自然分层空间阴影（内含自适应百分比参数）
        shadow_map = generate_layered_shadow(mask_refined_np)
        bg_shadowed = c_np * (1.0 - shadow_map[..., np.newaxis])

        # 5. 溢光处理与合成
        alpha = (mask_refined_np.astype(np.float32) / 255.0)[:, :, np.newaxis]
        fg_final = apply_light_bleeding(fg_matched.astype(np.float32), bg_shadowed, alpha)

        output = fg_final * alpha + bg_shadowed * (1.0 - alpha)

        # 6. ISO 100 微量噪点统一质感
        noise = np.random.normal(0, 0.4, output.shape)
        Image.fromarray(np.clip(output + noise, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, example))

print(f"✅ 自适应物理光影和谐化处理完成，结果已存至: {out_dir}")