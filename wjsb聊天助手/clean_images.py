# -*- coding: utf-8 -*-
"""
=============================================================================
本地图片清洗：删除文字密集的商品广告图
=============================================================================
背景：百度图片搜文具时大量结果是带促销文字的商品详情页截图
（"开学热卖""9.9包邮""买1送1"），模型会学到认字而非认物体形状，
导致测试准确率低（剪刀类召回仅20%）。

原理：广告图有大量高对比横向文字笔画，用 OpenCV 自适应阈值 + 水平形态学
提取文字区域，统计像素占比。实测：广告图 0.06~0.13，干净实物图 <0.01。
阈值取 0.05，只删明显广告图，保留干净包装图。

被删的图片移到 ./rejected_ads/<类别>/ 备份，不直接删除。

运行：python clean_images.py
=============================================================================
"""

import os
import shutil
import glob
import cv2
import numpy as np
from PIL import Image

SRC_ROOT = "./stationery_images"
REJECT_ROOT = "./rejected_ads"
TEXT_THRESHOLD = 0.05
CATEGORIES = ["钢笔", "笔记本", "橡皮", "尺子", "剪刀"]


def text_score(path):
    """返回图片中横向文字笔画的像素占比，越高越可能是广告图。"""
    try:
        arr = np.array(Image.open(path).convert("RGB").resize((256, 256)))
    except Exception:
        return 1.0
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    bw = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 10
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    horizontal = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
    return float((horizontal > 0).mean())


def clean():
    total_removed = 0
    print("========== 本地图片清洗（删除文字广告图）==========")
    for cat in CATEGORIES:
        src_dir = os.path.join(SRC_ROOT, cat)
        reject_dir = os.path.join(REJECT_ROOT, cat)
        os.makedirs(reject_dir, exist_ok=True)
        files = glob.glob(os.path.join(src_dir, "*.jpg"))
        removed = 0
        for f in files:
            score = text_score(f)
            if score > TEXT_THRESHOLD:
                shutil.move(f, os.path.join(reject_dir, os.path.basename(f)))
                removed += 1
        kept = len(files) - removed
        total_removed += removed
        print(f"  「{cat}」：原 {len(files)} 张 → 保留 {kept} 张，"
              f"移除广告图 {removed} 张（阈值 {TEXT_THRESHOLD}）")
    print(f"\n合计移除 {total_removed} 张广告图，备份在 {REJECT_ROOT}/")


if __name__ == "__main__":
    clean()
