# -*- coding: utf-8 -*-
"""
=============================================================================
⑩ 6 类数据集准备脚本（聊天助手新版类别体系）
=============================================================================
新版 6 类：订书机、笔、本子、尺子、橡皮、杯子
其中「杯子」为非文具干扰项。

数据来源：
  - 笔    ← 复用旧「钢笔」清洗图
  - 本子  ← 复用旧「笔记本」清洗图
  - 橡皮  ← 复用旧「橡皮」清洗图
  - 尺子  ← 复用旧「尺子」清洗图
  - 订书机 ← 由 11.download_stapler_cup.py 爬取
  - 杯子   ← 由 11.download_stapler_cup.py 爬取

本脚本只做「复用 4 类 + 建目录」，输出 ./stationery6_images/<类别>/。
随后运行 11 爬新两类，再运行 12.split_6class.py 划分。

运行：python 10.prepare_6class_data.py
=============================================================================
"""

import os
import shutil

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "stationery_images")          # 旧清洗图（原始目录）
DST = os.path.join(BASE, "stationery6_images")         # 新 6 类图目录

# 旧类别 -> 新类别 映射（其余两类由爬虫补）
REUSE_MAP = {
    "钢笔": "笔",
    "笔记本": "本子",
    "橡皮": "橡皮",
    "尺子": "尺子",
}

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    os.makedirs(DST, exist_ok=True)
    for old, new in REUSE_MAP.items():
        src_dir = os.path.join(SRC, old)
        dst_dir = os.path.join(DST, new)
        os.makedirs(dst_dir, exist_ok=True)
        if not os.path.isdir(src_dir):
            print(f"  跳过：源目录不存在 {src_dir}")
            continue
        count = 0
        for name in os.listdir(src_dir):
            if os.path.splitext(name)[1].lower() not in VALID_EXTS:
                continue
            shutil.copy2(os.path.join(src_dir, name), os.path.join(dst_dir, name))
            count += 1
        print(f"  {old} -> {new}：复制 {count} 张")

    # 为两类新图建空目录
    for c in ("订书机", "杯子"):
        os.makedirs(os.path.join(DST, c), exist_ok=True)
        print(f"  新建目录：{c}（等待爬虫填充）")

    print(f"\n完成，图片根目录：{DST}")
    print("下一步：python 11.download_stapler_cup.py")


if __name__ == "__main__":
    main()
