# -*- coding: utf-8 -*-
"""
=============================================================================
② 数据集划分脚本（8:2 训练/测试集）
=============================================================================
对应原水果项目 2.split_data.py。

遍历 ./stationery_images/ 下每个类别文件夹，用固定随机种子 42 打乱后按 8:2
复制到 ./stationery_images_split/train 与 ./stationery_images_split/test。
逐类别划分，保证每类都有训练/测试样本，避免类别不均衡。

运行：python 2.split_data.py
=============================================================================
"""

import os
import random
import shutil

# 配置
SOURCE_DIR = "./stationery_images"                  # 原始图片根目录
TARGET_DIR = "./stationery_images_split"            # 划分后输出根目录
TRAIN_RATIO = 0.8                                   # 训练集比例
RANDOM_SEED = 42                                    # 固定种子，保证可复现
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}      # 合法图片后缀（小写）


def split_train_test_dataset():
    """按类别执行 8:2 划分，返回训练集与测试集总数量。"""
    if not os.path.isdir(SOURCE_DIR):
        print(f"未找到原始图片目录：{SOURCE_DIR}")
        print("请先运行 1.data_download.py 采集图片。")
        return 0, 0

    train_root = os.path.join(TARGET_DIR, "train")
    test_root = os.path.join(TARGET_DIR, "test")

    # 清空旧的划分结果，避免混入上次的图片
    for root in (train_root, test_root):
        if os.path.isdir(root):
            shutil.rmtree(root)
        os.makedirs(root, exist_ok=True)

    random.seed(RANDOM_SEED)                        # 固定随机种子

    total_train = 0
    total_test = 0

    print("========== 开始划分训练集/测试集（8:2）==========")
    # 只遍历目录（每个类别是一个文件夹）
    categories = [
        name for name in sorted(os.listdir(SOURCE_DIR))
        if os.path.isdir(os.path.join(SOURCE_DIR, name))
    ]

    if not categories:
        print(f"{SOURCE_DIR} 下没有类别文件夹，请先采集图片。")
        return 0, 0

    for category in categories:
        source_path = os.path.join(SOURCE_DIR, category)

        # 关键：用后缀转小写 + 集合判断，避免 Windows 下 glob 大小写重复匹配
        # （早期版本多个后缀分别 glob，会把每张图统计两次）
        images = [
            os.path.join(source_path, name)
            for name in os.listdir(source_path)
            if os.path.isfile(os.path.join(source_path, name))
            and os.path.splitext(name)[1].lower() in VALID_EXTS
        ]

        random.shuffle(images)                      # 打乱
        split_idx = int(len(images) * TRAIN_RATIO)
        train_images = images[:split_idx]
        test_images = images[split_idx:]

        # 为目标类别创建目录
        os.makedirs(os.path.join(train_root, category), exist_ok=True)
        os.makedirs(os.path.join(test_root, category), exist_ok=True)

        # 复制（不是移动），保留原始数据
        for img_path in train_images:
            shutil.copy2(img_path, os.path.join(train_root, category, os.path.basename(img_path)))
        for img_path in test_images:
            shutil.copy2(img_path, os.path.join(test_root, category, os.path.basename(img_path)))

        total_train += len(train_images)
        total_test += len(test_images)
        print(f"  「{category}」：总 {len(images)} 张 → "
              f"训练集 {len(train_images)} 张 | 测试集 {len(test_images)} 张")

    print("\n========== 数据集划分完成 ==========")
    print(f"  整体统计：训练集 {total_train} 张 | 测试集 {total_test} 张")
    print(f"  输出目录：{TARGET_DIR}")
    return total_train, total_test


if __name__ == "__main__":
    split_train_test_dataset()
