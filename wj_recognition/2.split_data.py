
import os

# 保证从任意目录启动都能找到数据与模型
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import random
import shutil

import numpy as np
from PIL import Image

# opencv 只用来做“右下角文字水印”检测，缺少时自动跳过水印检测，不影响其他清洗项
try:
    import cv2
except ImportError:
    cv2 = None

# ==================== 1. 清洗参数（老师原代码没有，这里按清洗要求新增） ====================
valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}   # 老师代码的写法：取一次后缀、转小写判断

MIN_SIDE = 200           # 最短边小于 200 像素：尺寸过小
MIN_FILE_KB = 4          # 小于 4KB：多半是坏图或占位图
BLUR_THRESHOLD = 50.0    # 拉普拉斯方差低于 50：模糊严重
HASH_DISTANCE = 6        # 汉明距离 <= 6：重复或高度相似
CHECK_WATERMARK = True   # 是否检测右下角文字水印（需要 opencv）


# ==================== 2. 清洗用的小工具函数 ====================

def image_dhash(image, hash_size=8):
    """计算图片的 dHash（差值哈希），用来判断重复 / 高度相似"""
    small = image.convert("L").resize((hash_size + 1, hash_size), Image.LANCZOS)
    pixels = np.asarray(small, dtype=np.int16)

    bits = 0
    for value in (pixels[:, 1:] > pixels[:, :-1]).flatten():
        bits = (bits << 1) | int(value)
    return bits


def hamming_distance(hash_a, hash_b):
    """计算两个哈希值的汉明距离"""
    return bin(hash_a ^ hash_b).count("1")


def laplacian_variance(image):
    """拉普拉斯方差，值越小说明越模糊（用 numpy 算，不依赖 opencv）"""
    gray = np.asarray(image.convert("L"), dtype=np.float64)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0

    lap = (-4 * gray[1:-1, 1:-1]
           + gray[:-2, 1:-1]
           + gray[2:, 1:-1]
           + gray[1:-1, :-2]
           + gray[1:-1, 2:])
    return float(lap.var())


def is_near_solid(image):
    """几乎纯色 / 几乎没有内容的图，主体不明确，清洗掉"""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    return float(gray.std()) < 12.0


def has_watermark(image):
    """
    保守地检测“右下角文字水印”：
    统计右下角区域里细小的、像文字笔画的高对比连通块，
    数量特别多时判定为带水印。阈值故意设得比较严，避免误删正常商品图。
    """
    if cv2 is None:
        return False

    width, height = image.size
    if width < 60 or height < 60:
        return False

    corner = image.crop((int(width * 0.62), int(height * 0.72), width, height)).convert("L")
    corner_array = np.asarray(corner, dtype=np.uint8)
    if corner_array.size == 0:
        return False

    edges = cv2.Canny(corner_array, 60, 160)
    num, _, stats, _ = cv2.connectedComponentsWithStats(edges, 8)

    text_like = 0
    for index in range(1, num):
        area = stats[index, cv2.CC_STAT_AREA]
        item_height = stats[index, cv2.CC_STAT_HEIGHT]
        if 3 <= area <= 120 and item_height <= 18:
            text_like += 1

    return text_like >= 80


# ==================== 3. 数据清洗（新增，老师原代码没有） ====================

def clean_class_images(class_path):
    """
    对一个类别目录做清洗，直接删除不合格图片。
    返回：(清洗后合法的文件名列表, 各类删除数量字典)
    """
    removed = {
        "无法打开或已损坏": 0,
        "尺寸过小": 0,
        "模糊严重": 0,
        "主体不明确": 0,
        "重复或高度相似": 0,
        "疑似水印": 0,
    }

    valid_images = []
    seen_hashes = []

    if cv2 is None and CHECK_WATERMARK:
        print("    [提示] 未安装 opencv，本次跳过“右下角文字水印”检测")

    for file_name in sorted(os.listdir(class_path)):
        if os.path.splitext(file_name)[1].lower() not in valid_exts:
            continue

        file_path = os.path.join(class_path, file_name)
        if not os.path.isfile(file_path):
            continue

        # 1) 文件大小 + 能否正常打开
        try:
            if os.path.getsize(file_path) < MIN_FILE_KB * 1024:
                raise ValueError("文件小于 %dKB" % MIN_FILE_KB)
            with Image.open(file_path) as image:
                image.load()
                image = image.convert("RGB")
        except Exception as error:
            removed["无法打开或已损坏"] += 1
            print("    [删除] 无法打开或已损坏：%s（%s）" % (file_name, error))
            os.remove(file_path)
            continue

        # 2) 尺寸过小
        width, height = image.size
        if min(width, height) < MIN_SIDE:
            removed["尺寸过小"] += 1
            print("    [删除] 尺寸过小：%s（%dx%d）" % (file_name, width, height))
            os.remove(file_path)
            continue

        # 3) 主体不明确（几乎纯色）
        if is_near_solid(image):
            removed["主体不明确"] += 1
            print("    [删除] 主体不明确：%s" % file_name)
            os.remove(file_path)
            continue

        # 4) 模糊严重
        if laplacian_variance(image) < BLUR_THRESHOLD:
            removed["模糊严重"] += 1
            print("    [删除] 模糊严重：%s" % file_name)
            os.remove(file_path)
            continue

        # 5) 明显水印
        if CHECK_WATERMARK and has_watermark(image):
            removed["疑似水印"] += 1
            print("    [删除] 疑似带水印：%s" % file_name)
            os.remove(file_path)
            continue

        # 6) 重复 / 高度相似
        current_hash = image_dhash(image)
        duplicated = False
        for old_hash in seen_hashes:
            if hamming_distance(current_hash, old_hash) <= HASH_DISTANCE:
                duplicated = True
                break
        if duplicated:
            removed["重复或高度相似"] += 1
            print("    [删除] 重复或高度相似：%s" % file_name)
            os.remove(file_path)
            continue

        seen_hashes.append(current_hash)
        valid_images.append(file_name)

    return valid_images, removed


# ==================== 4. 划分函数（老师原有函数，只增加清洗和统计） ====================

def split_train_test_dataset(source_dir, target_dir, train_ratio=0.8, seed=42):
    random.seed(seed)

    if not os.path.isdir(source_dir):
        print("原始数据目录不存在：%s，请先运行 python 1.data_download.py" % source_dir)
        return

    train_dir = os.path.join(target_dir, "train")
    test_dir = os.path.join(target_dir, "test")

    print("========== 开始划分训练集/测试集（8:2）==========")

    summary = []

    for class_name in os.listdir(source_dir):
        class_path = os.path.join(source_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        # 原始数量（清洗前）
        raw_images = [
            name for name in os.listdir(class_path)
            if os.path.isfile(os.path.join(class_path, name))
            and os.path.splitext(name)[1].lower() in valid_exts
        ]
        raw_count = len(raw_images)

        # 划分前先清洗
        print("\n---------- 清洗类别：%s ----------" % class_name)
        images, removed = clean_class_images(class_path)

        if not images:
            print("[警告] %s 清洗后没有可用图片，跳过该类别的划分" % class_name)
            summary.append((class_name, raw_count, 0, 0, 0))
            continue

        random.shuffle(images)

        split_point = int(len(images) * train_ratio)
        train_images = images[:split_point]
        test_images = images[split_point:]

        train_class_dir = os.path.join(train_dir, class_name)
        test_class_dir = os.path.join(test_dir, class_name)

        # 重新划分时先清掉该类别的旧文件，保证数量统计和复制结果准确
        if os.path.isdir(train_class_dir):
            shutil.rmtree(train_class_dir)
        if os.path.isdir(test_class_dir):
            shutil.rmtree(test_class_dir)
        os.makedirs(train_class_dir, exist_ok=True)
        os.makedirs(test_class_dir, exist_ok=True)

        for img in train_images:
            src = os.path.join(class_path, img)
            dst = os.path.join(train_class_dir, img)
            shutil.copy2(src, dst)

        for img in test_images:
            src = os.path.join(class_path, img)
            dst = os.path.join(test_class_dir, img)
            shutil.copy2(src, dst)

        # 老师原有的输出格式 + 本次要求补充的数量统计
        print("📁 「%s」：原始 %d 张 → 清洗后 %d 张 → 训练集 %d 张 | 测试集 %d 张"
              % (class_name, raw_count, len(images), len(train_images), len(test_images)))
        removed_text = "，".join("%s %d 张" % (key, value)
                                 for key, value in removed.items() if value > 0)
        if removed_text:
            print("    清理明细：%s" % removed_text)

        summary.append((class_name, raw_count, len(images), len(train_images), len(test_images)))

    # ==================== 整体统计 ====================
    print("\n========== 数据集划分完成 ==========")

    total_raw = total_clean = total_train = total_test = 0
    for class_name, raw_count, clean_count, train_count, test_count in summary:
        print("  %-6s 原始 %3d 张 | 清洗后 %3d 张 | 训练集 %3d 张 | 测试集 %3d 张"
              % (class_name, raw_count, clean_count, train_count, test_count))
        total_raw += raw_count
        total_clean += clean_count
        total_train += train_count
        total_test += test_count

    print("  %-6s 原始 %3d 张 | 清洗后 %3d 张 | 训练集 %3d 张 | 测试集 %3d 张"
          % ("合计", total_raw, total_clean, total_train, total_test))
    print("📊 整体统计：训练集 %d 张 | 测试集 %d 张" % (total_train, total_test))
    print("训练集目录：%s" % os.path.abspath(train_dir))
    print("测试集目录：%s" % os.path.abspath(test_dir))


if __name__ == "__main__":
    split_train_test_dataset(
        source_dir="./stationery_images",
        target_dir="./stationery_images_split",
        train_ratio=0.8,
        seed=42
    )
