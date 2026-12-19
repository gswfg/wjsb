# -*- coding: utf-8 -*-
"""
=============================================================================
⑪ 新类别图片采集（订书机 + 杯子）
=============================================================================
沿用 1.data_download.py 已验证的百度图片反爬方案：
  - Session 预热拿 Cookie
  - 浏览器指纹头
  - 标题黑名单过滤
  - 长宽比过滤 + MD5 去重

「杯子」为非文具干扰项，独立成类。
输出目录：./stationery6_images/订书机/、./stationery6_images/杯子/

运行：python 11.download_stapler_cup.py
=============================================================================
"""

import os
import io
import time
import hashlib
import requests
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
SAVE_ROOT = os.path.join(BASE, "stationery6_images")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
URL_TEMPLATE = (
    "https://image.baidu.com/search/acjson"
    "?tn=resultjson_com&word={word}&pn={pn}&rn=30"
    "&ala=0&nojc=0&newReq=1"
)

ECOMMERCE_BLOCK = [
    "包邮", "旗舰店", "正品", "特价", "下单", "优惠券", "领券", "秒杀",
    "爆款", "热卖", "促销", "限时", "抢购", "工厂店", "直销", "批发",
    "一件代发", "详情", "咨询客服", "满减", "到手价", "原价", "售价",
    "自营", "官方旗舰", "直播间", "橱窗", "小黄车", "福利",
]

CATEGORY_CONFIG = {
    "订书机": {
        "keyword": "订书机 文具 学生",
        "block": ["订书钉", "起钉器", "视频", "教程", "小说", "枪式",
                  "电动", "工业", "重型", "装修", "射钉"],
    },
    "杯子": {
        "keyword": "杯子 水杯 马克杯",
        "block": ["杯具", "杯架", "杯垫", "测量杯", "量杯", "视频",
                  "教程", "保温杯排行榜", "杯子蛋糕", "杯面"],
    },
}


class Spider:
    def __init__(self, category, keyword, block_words, save_dir, target_count=120):
        self.category = category
        self.keyword = keyword
        self.block_words = [w.lower() for w in (ECOMMERCE_BLOCK + block_words)]
        self.directory = save_dir
        self.target_count = target_count
        self.i = 1
        # 续爬：从已有图片数接着编号，避免覆盖
        existing = [f for f in os.listdir(save_dir)
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        self.i = len(existing) + 1
        self.hashes = set()
        for f in existing:
            try:
                with open(os.path.join(save_dir, f), "rb") as fh:
                    self.hashes.add(hashlib.md5(fh.read()).hexdigest())
            except Exception:
                pass
        os.makedirs(save_dir, exist_ok=True)
        self.session = None
        self._init_session()

    def _init_session(self):
        s = requests.Session()
        s.headers.update({
            "User-Agent": USER_AGENT,
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        })
        try:
            s.get("https://image.baidu.com/", timeout=15)
        except Exception as e:
            print(f"  预热失败（继续尝试）：{e}")
        self.session = s

    def _api_headers(self):
        return {
            "Accept": "*/*",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Referer": ("https://image.baidu.com/search/index?tn=baiduimage&word="
                        + requests.utils.quote(self.keyword)),
            "X-Requested-With": "XMLHttpRequest",
            "sec-ch-ua": '"Chromium";v="131", "Not_A Brand";v="24"',
            "sec-ch-ua-mobile": "?0",
            "sec-ch-ua-platform": '"Windows"',
            "Sec-Fetch-Dest": "empty",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Site": "same-origin",
        }

    @staticmethod
    def fix_url(url):
        if not url:
            return None
        if url.startswith("//"):
            return "https:" + url
        if url.startswith("http://"):
            return "https://" + url[len("http://"):]
        return url if url.startswith("https://") else None

    def title_ok(self, title):
        if not title:
            return True
        low = title.lower()
        return not any(w in low for w in self.block_words)

    def get_urls(self, page):
        pn = page * 30
        url = URL_TEMPLATE.format(word=requests.utils.quote(self.keyword), pn=pn)
        for attempt in range(2):
            try:
                resp = self.session.get(url, headers=self._api_headers(), timeout=15)
                payload = resp.json()
            except Exception as e:
                print(f"  第 {page+1} 页请求失败：{e}")
                return []
            if payload.get("antiFlag") or "Forbid" in str(payload.get("message", "")):
                if attempt == 0:
                    print("  反爬拦截，重建会话重试...")
                    self._init_session()
                    time.sleep(2)
                    continue
                print("  重试仍被拦截")
                return []
            data = payload.get("data") or {}
            items = data.get("images", []) if isinstance(data, dict) else data
            out = []
            for it in items:
                if not isinstance(it, dict):
                    continue
                title = it.get("titleShow") or ""
                if not self.title_ok(title):
                    continue
                u = (it.get("thumburl") or it.get("objurl")
                     or it.get("hoverURL") or it.get("objURL"))
                fixed = self.fix_url(u)
                if fixed:
                    out.append((fixed, title))
            return out
        return []

    @staticmethod
    def good_photo(content):
        try:
            with Image.open(io.BytesIO(content)) as im:
                w, h = im.size
            return max(w, h) / max(min(w, h), 1) <= 2.5
        except Exception:
            return False

    def download(self, url):
        try:
            resp = self.session.get(url, headers={"Referer": "https://image.baidu.com/"},
                                    stream=True, timeout=15)
            if resp.status_code != 200:
                return False
            if "image" not in resp.headers.get("Content-Type", ""):
                return False
            content = resp.content
            if len(content) < 2048 or not self.good_photo(content):
                return False
            md5 = hashlib.md5(content).hexdigest()
            if md5 in self.hashes:
                return False
            self.hashes.add(md5)
            path = os.path.join(self.directory, f"{self.category}_{self.i}.jpg")
            with open(path, "wb") as f:
                f.write(content)
            self.i += 1
            return True
        except Exception:
            return False

    def run(self, max_pages=14):
        print(f"开始爬取「{self.category}」：{self.keyword} | 目标 {self.target_count} 张")
        need = self.target_count - (self.i - 1)
        if need <= 0:
            print(f"  已有 {self.i-1} 张，达到目标，跳过")
            return self.i - 1
        for page in range(max_pages):
            if self.i - 1 >= self.target_count:
                break
            items = self.get_urls(page)
            if not items:
                print(f"  第 {page+1} 页无有效链接，停止")
                break
            for url, _ in items:
                if self.i - 1 >= self.target_count:
                    break
                if self.download(url):
                    time.sleep(0.2)
            time.sleep(0.8)
        print(f"「{self.category}」完成：现有 {self.i-1} 张")
        return self.i - 1


if __name__ == "__main__":
    TARGET = 120
    for category, cfg in CATEGORY_CONFIG.items():
        save_dir = os.path.join(SAVE_ROOT, category)
        os.makedirs(save_dir, exist_ok=True)
        Spider(category, cfg["keyword"], cfg["block"], save_dir, TARGET).run()
    print("订书机、杯子采集完成！")
