"""Deterministic degradation generators for VisDrone-C.

The configured condition space contains 14 single degradations at five
severities and eight composite degradations at three severities. All functions
accept and return ``uint8`` BGR images with shape ``H x W x 3``.
"""
import cv2
import inspect
import numpy as np
import yaml
from pathlib import Path


def load_config(config_path="configs/corruptions.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ============================================================
# 单一退化函数
# ============================================================

def apply_low_light(img, brightness):
    """低光照：gamma 校正，brightness<0 时变暗"""
    gamma = 1.0 + abs(brightness)  # brightness=-0.9 -> gamma=1.9
    table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(img, table)


def apply_overexposure(img, brightness):
    """过曝：gamma 校正，brightness>0 时变亮"""
    gamma = max(0.1, 1.0 - brightness)  # brightness=1.0 -> gamma=0.1
    table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(img, table)


def apply_contrast_drop(img, contrast):
    """对比度下降：alpha 缩放，contrast 范围 0.05~0.8"""
    alpha = contrast  # 直接作为 alpha
    return cv2.convertScaleAbs(img, alpha=alpha, beta=128 * (1 - alpha))


def apply_motion_blur(img, blur_limit):
    """运动模糊：水平方向运动核"""
    k = int(blur_limit)
    if k % 2 == 0:
        k += 1
    kernel = np.zeros((k, k))
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, kernel)


def apply_gaussian_blur(img, blur_limit):
    """高斯模糊"""
    k = int(blur_limit)
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(img, (k, k), 0)


def apply_gaussian_noise(img, var_limit):
    """高斯噪声"""
    var = float(var_limit)
    sigma = var ** 0.5
    gaussian = np.random.normal(0, sigma, img.shape)
    noisy = img.astype(np.float32) + gaussian
    return np.clip(noisy, 0, 255).astype(np.uint8)


def apply_salt_pepper(img, p):
    """椒盐噪声：p 为噪声像素比例"""
    noisy = img.copy()
    n_salt = int(p * img.size / 6)  # 盐
    n_pepper = int(p * img.size / 6)  # 椒
    # 盐（白）
    coords = [np.random.randint(0, i - 1, int(n_salt)) for i in img.shape[:2]]
    noisy[coords[0], coords[1], :] = 255
    # 椒（黑）
    coords = [np.random.randint(0, i - 1, int(n_pepper)) for i in img.shape[:2]]
    noisy[coords[0], coords[1], :] = 0
    return noisy


def apply_fog(img, fog_coef):
    """雾：大气散射模型 I = J*t + A*(1-t)，A=255（白色大气光）"""
    t = 1.0 - float(fog_coef)  # 透射率
    foggy = img.astype(np.float32) * t + 255.0 * (1 - t)
    return np.clip(foggy, 0, 255).astype(np.uint8)


def apply_rain(img, drop_length, drop_width=1):
    """雨：随机雨线叠加"""
    rainy = img.copy().astype(np.float32)
    h, w = img.shape[:2]
    n_drops = int(h * w * 0.003)  # 雨线数量
    length = int(drop_length)
    for _ in range(n_drops):
        x = np.random.randint(0, w)
        y = np.random.randint(0, h - length)
        # 雨线：从 (x,y) 到 (x+rand, y+length)，半透明白色
        x_end = x + np.random.randint(-2, 3)
        cv2.line(rainy, (x, y), (x_end, y + length), (200, 200, 200), drop_width, cv2.LINE_AA)
    return np.clip(rainy, 0, 255).astype(np.uint8)


def apply_snow(img, snow_point):
    """雪：随机雪点叠加"""
    snowy = img.copy().astype(np.float32)
    h, w = img.shape[:2]
    n_flakes = int(h * w * 0.005 * snow_point)
    for _ in range(n_flakes):
        x = np.random.randint(0, w)
        y = np.random.randint(0, h)
        r = np.random.randint(1, 3)
        cv2.circle(snowy, (x, y), r, (255, 255, 255), -1)
    return np.clip(snowy, 0, 255).astype(np.uint8)


def apply_lens_flare(img, src_radius):
    """镜头眩光：随机位置圆形光源 + 光晕"""
    flare = img.copy().astype(np.float32)
    h, w = img.shape[:2]
    # 光源位置：随机在图像上半部分
    cx = np.random.randint(w // 4, 3 * w // 4)
    cy = np.random.randint(0, h // 3)
    radius = int(src_radius)
    # 创建光晕
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    mask = np.clip(1 - dist / (radius * 2), 0, 1)
    mask = mask ** 2  # 衰减
    flare += mask[:, :, None] * 200  # 叠加白色光晕
    return np.clip(flare, 0, 255).astype(np.uint8)


def apply_jpeg_compression(img, quality):
    """JPEG 压缩"""
    q = int(quality)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), q]
    _, encoded = cv2.imencode(".jpg", img, encode_param)
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def apply_resolution_drop(img, scale):
    """分辨率下降：下采样再上采样"""
    h, w = img.shape[:2]
    new_h, new_w = max(1, int(h * scale)), max(1, int(w * scale))
    small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def apply_color_shift(img, hue_shift):
    """色彩偏移：HSV 空间调整色相"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# 退化函数字典
CORRUPTION_FUNCS = {
    "low_light": apply_low_light,
    "overexposure": apply_overexposure,
    "contrast_drop": apply_contrast_drop,
    "motion_blur": apply_motion_blur,
    "gaussian_blur": apply_gaussian_blur,
    "gaussian_noise": apply_gaussian_noise,
    "salt_pepper": apply_salt_pepper,
    "fog": apply_fog,
    "rain": apply_rain,
    "snow": apply_snow,
    "lens_flare": apply_lens_flare,
    "jpeg_compression": apply_jpeg_compression,
    "resolution_drop": apply_resolution_drop,
    "color_shift": apply_color_shift,
}


def apply_single_corruption(img, corruption_key, level, config, seed=42):
    """
    应用单一退化
    corruption_key: 配置中的键名，如 'low_light'
    level: 0-4 强度等级
    """
    np.random.seed(seed)
    corr = config["single_corruptions"][corruption_key]
    func = CORRUPTION_FUNCS[corruption_key]
    # 只传函数签名中接受的参数
    sig = inspect.signature(func)
    accepted = set(sig.parameters.keys())
    params = {}
    for pname, pvals in corr["params"].items():
        if pname not in accepted:
            continue
        if isinstance(pvals, list):
            params[pname] = pvals[level]
        else:
            params[pname] = pvals
    return func(img, **params)


def apply_composite_corruption(img, composite_key, level_idx, config, seed=42):
    """
    应用组合退化
    composite_key: C1-C8
    level_idx: 0/1/2 对应 L1/L2/L3（配置中的 levels 索引）
    """
    np.random.seed(seed)
    comp = config["composite_corruptions"][composite_key]
    level = comp["levels"][level_idx]  # 映射到单一退化的 Level
    result = img.copy()
    for i, ckey in enumerate(comp["components"]):
        result = apply_single_corruption(result, ckey, level, config, seed=seed + i)
    return result


def get_all_condition_names(config):
    """返回所有 94 个退化条件的名称列表"""
    conditions = []
    for ckey in config["single_corruptions"]:
        for lv in range(5):
            conditions.append(f"{ckey}_L{lv}")
    for ckey in config["composite_corruptions"]:
        comp = config["composite_corruptions"][ckey]
        for i, lv in enumerate(comp["levels"]):
            conditions.append(f"{ckey}_L{lv}")
    return conditions


if __name__ == "__main__":
    # 快速自测：生成一张测试图，应用所有退化
    config = load_config()
    img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    for ckey in config["single_corruptions"]:
        out = apply_single_corruption(img, ckey, 2, config)
        assert out.shape == img.shape, f"{ckey} shape mismatch"
        assert out.dtype == np.uint8, f"{ckey} dtype mismatch"
    for ckey in config["composite_corruptions"]:
        out = apply_composite_corruption(img, ckey, 1, config)
        assert out.shape == img.shape
    print(f"所有退化函数自测通过，共 {len(get_all_condition_names(config))} 个条件")
