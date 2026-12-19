# -*- coding: utf-8 -*-
"""
=============================================================================
⑫ 6 类数据集划分（8:2）
=============================================================================
把 ./stationery6_images/ 下 6 类图片按 8:2 划分到
./stationery6_split/train 与 ./stationery6_split/test。

固定随机种子 42，逐类别划分，保证每类都有训练/测试样本。
运行：python 12.split_6class.py
=============================================================================
"""

import os
import random
import shutil

BASE = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR = os.path.join(BASE, "stationery6_images")
TARGET_DIR = os.path.join(BASE, "stationery6_split")
TRAIN_RATIO = 0.8
RANDOM_SEED = 42
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
CLASSES = ["订书机", "笔", "本子", "尺子", "橡皮", "杯子"]


def main():
    if not os.path.isdir(SOURCE_DIR):
        print(f"未找到图片目录：{SOURCE_DIR}")
        return 0, 0

    train_root = os.path.join(TARGET_DIR, "train")
    test_root = os.path.join(TARGET_DIR, "test")
    for root in (train_root, test_root):
        if os.path.isdir(root):
            shutil.rmtree(root)
        os.makedirs(root, exist_ok=True)

    random.seed(RANDOM_SEED)
    total_train = total_test = 0
    print("========== 6 类数据集划分（8:2）==========")
    for category in CLASSES:
        src = os.path.join(SOURCE_DIR, category)
        if not os.path.isdir(src):
            print(f"  警告：缺少类别目录 {category}，跳过")
            continue
        images = [os.path.join(src, n) for n in os.listdir(src)
                  if os.path.isfile(os.path.join(src, n))
                  and os.path.splitext(n)[1].lower() in VALID_EXTS]
        random.shuffle(images)
        split_idx = int(len(images) * TRAIN_RATIO)
        train_imgs, test_imgs = images[:split_idx], images[split_idx:]
        os.makedirs(os.path.join(train_root, category), exist_ok=True)
        os.makedirs(os.path.join(test_root, category), exist_ok=True)
        for p in train_imgs:
            shutil.copy2(p, os.path.join(train_root, category, os.path.basename(p)))
        for p in test_imgs:
            shutil.copy2(p, os.path.join(test_root, category, os.path.basename(p)))
        total_train += len(train_imgs)
        total_test += len(test_imgs)
        print(f"  「{category}」：共 {len(images)} 张 → 训练 {len(train_imgs)} | 测试 {len(test_imgs)}")

    print(f"\n完成：训练 {total_train} 张 | 测试 {total_test} 张")
    print(f"输出：{TARGET_DIR}")
    return total_train, total_test


if __name__ == "__main__":
    main()
