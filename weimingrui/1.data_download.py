# -*- coding: utf-8 -*-
"""
=============================================================================
① 文具图片采集脚本（百度图片 JSON 接口爬虫 + 内容清洗）
=============================================================================
对应原水果项目 1.download_data.py，采集 5 种文具：
    钢笔、笔记本、橡皮、尺子、剪刀
图片保存到 ./stationery_images/<类别名>/ 目录下。

【2026-12 反爬修复】
  - requests.Session 先访问百度首页拿 Cookie（否则返回 Forbid spider access）
  - 补齐 sec-ch-ua / Sec-Fetch-* 浏览器指纹头
  - 被拦截时自动重建会话重试一次

【2026-12 内容清洗（本次新增）】
  首轮爬取准确率仅 58.67%，根因是"笔记本"搜出一堆笔记本电脑等错图。
  三道清洗防线：
    1) 消歧关键词：每类用带限定词的搜索词（如"纸质笔记本 手账"），
       从源头大幅减少歧义图。
    2) 标题黑名单：读百度返回的 titleShow 字段，命中负面词（如"电脑、
       橡皮泥、卷尺"）的图片直接跳过，不下载。
    3) 内容去重：按图片字节 MD5 去重，避免同图重复占名额。

运行：python 1.data_download.py
=============================================================================
"""

import os
import io
import time
import hashlib
import requests
from PIL import Image


# 浏览器指纹（UA 主版本需与 sec-ch-ua 中的 Chromium 一致）
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

URL_TEMPLATE = (
    "https://image.baidu.com/search/acjson"
    "?tn=resultjson_com&word={word}&pn={pn}&rn=30"
    "&ala=0&nojc=0&newReq=1"
)

# ---------------------------------------------------------------------------
# 全局电商黑名单：商品详情页截图/促销图的标题几乎都带这些词。
# 实测剪刀类召回率仅 20%，根因是训练图混进大量"9.9包邮/旗舰店"文字截图，
# 模型学到认字而非认形状。这些词对所有类别统一生效。
# ---------------------------------------------------------------------------
ECOMMERCE_BLOCK = [
    "包邮", "旗舰店", "正品", "特价", "下单", "优惠券", "领券", "秒杀",
    "爆款", "热卖", "促销", "限时", "抢购", "工厂店", "直销", "批发",
    "一件代发", "详情", "咨询客服", "满减", "到手价", "原价", "售价",
    "自营", "官方旗舰", "直播间", "橱窗", "小黄车", "鼓掌", "福利",
]

# ---------------------------------------------------------------------------
# 每类配置：搜索关键词 + 标题黑名单（命中即丢弃，不下载）
# 关键词经实测：加限定词后 "笔记本" 从"笔记本电脑"变成纯纸质本子
# ---------------------------------------------------------------------------
CATEGORY_CONFIG = {
    "钢笔": {
        "keyword": "钢笔 墨水笔 文具",
        "block": ["电脑", "手机", "教程", "视频", "小说", "笔芯", "墨囊"],
    },
    "笔记本": {
        "keyword": "纸质笔记本 手账",
        # 核心：百度"笔记本"默认指笔记本电脑，必须过滤掉
        "block": ["电脑", "笔记本电", "thinkpad", "联想", "小新", "华硕", "戴尔",
                  "轻薄本", "游戏本", "锐龙", "显卡", "处理器", "内存", "硬盘",
                  "键盘", "鼠标", "二手", "报价", "评测", "拆机", "系统", "win1",
                  "macbook", "ipad", "平板", "支架", "贴膜"],
    },
    "橡皮": {
        "keyword": "橡皮擦 文具 学生",
        "block": ["橡皮泥", "彩泥", "黏土", "粘土", "泥巴", "冰淇淋",
                  "雪糕", "蛋糕", "软件", "擦除"],
    },
    "尺子": {
        "keyword": "尺子 直尺 文具 学生",
        "block": ["卷尺", "量角器", "三角板", "体温", "身高", "尺子下载",
                  "软件", "测量仪", "激光"],
    },
    "剪刀": {
        "keyword": "剪刀 文具 手工 学生",
        "block": ["理发", "剪发", "美发", "园艺", "厨房", "裁缝", "手术",
                  "剪刀手", "视频剪辑", "剪辑软件"],
    },
}


class BaiduImageSpider:
    """百度图片爬虫：按关键词分页抓取图片直链，经标题过滤+去重后下载。"""

    def __init__(self, category, keyword, block_words, save_dir, target_count=150):
        """
        参数：
            category    (str): 类别名（也是保存子目录名，如"钢笔"）
            keyword     (str): 消歧后的搜索关键词
            block_words (list): 标题黑名单，命中则跳过
            save_dir    (str): 保存目录（如 ./stationery_images/钢笔/）
            target_count(int): 目标图片数量，达到即停止
        """
        self.category = category
        self.keyword = keyword
        # 全局电商词 + 类别专属词，统一转小写
        self.block_words = [w.lower() for w in (ECOMMERCE_BLOCK + block_words)]
        self.directory = save_dir
        self.target_count = target_count
        self.i = 1
        self.hashes = set()                         # 已下载图片的 MD5，用于去重
        self.session = None
        os.makedirs(self.directory, exist_ok=True)
        self._init_session()

    # ------------------------------------------------------------------
    # 会话与请求头
    # ------------------------------------------------------------------
    def _init_session(self):
        """预热会话：先访问百度图片首页获取 Cookie。"""
        s = requests.Session()
        s.headers.update({
            "User-Agent": USER_AGENT,
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        })
        try:
            s.get("https://image.baidu.com/", timeout=15)
        except Exception as e:
            print(f"  预热会话失败（将尝试无 Cookie 请求）：{e}")
        self.session = s

    def _api_headers(self):
        """请求 acjson 接口时使用的完整浏览器指纹头。"""
        return {
            "Accept": "*/*",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Referer": (
                "https://image.baidu.com/search/index"
                "?tn=baiduimage&word=" + requests.utils.quote(self.keyword)
            ),
            "X-Requested-With": "XMLHttpRequest",
            "sec-ch-ua": '"Chromium";v="131", "Not_A Brand";v="24"',
            "sec-ch-ua-mobile": "?0",
            "sec-ch-ua-platform": '"Windows"',
            "Sec-Fetch-Dest": "empty",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Site": "same-origin",
        }

    @staticmethod
    def fix_image_url(url):
        """修复图片链接：无协议头补 https://，http 强制 upgrade 到 https。"""
        if not url:
            return None
        if url.startswith("//"):
            return "https:" + url
        if url.startswith("http://"):
            return "https://" + url[len("http://"):]
        if url.startswith("https://"):
            return url
        return None

    # ------------------------------------------------------------------
    # 解析与清洗
    # ------------------------------------------------------------------
    def is_title_ok(self, title):
        """标题黑名单过滤：命中任一负面词返回 False。空标题放行（交给关键词保证质量）。"""
        if not title:
            return True
        low = title.lower()
        return not any(w in low for w in self.block_words)

    def get_image_urls(self, page):
        """
        请求一页并解析出 (图片直链, 标题) 列表，已做标题过滤。
        被反爬拦截时自动重建会话重试一次。
        """
        pn = page * 30
        url = URL_TEMPLATE.format(word=requests.utils.quote(self.keyword), pn=pn)

        for attempt in range(2):
            try:
                response = self.session.get(
                    url, headers=self._api_headers(), timeout=15
                )
                payload = response.json()
            except Exception as e:
                print(f"  第 {page + 1} 页请求/解析失败：{e}")
                return []

            if payload.get("antiFlag") or "Forbid" in str(payload.get("message", "")):
                if attempt == 0:
                    print("  检测到反爬拦截，重建会话重试中...")
                    self._init_session()
                    time.sleep(2)
                    continue
                print("  重试后仍被反爬拦截，请稍后再试")
                return []

            data = payload.get("data") or {}
            items = data.get("images", []) if isinstance(data, dict) else data

            result = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                title = item.get("titleShow") or ""
                if not self.is_title_ok(title):
                    continue
                img_url = (
                    item.get("thumburl") or item.get("objurl")
                    or item.get("hoverURL") or item.get("objURL")
                )
                fixed = self.fix_image_url(img_url)
                if fixed:
                    result.append((fixed, title))
            return result
        return []

    @staticmethod
    def is_good_photo(content):
        """
        过滤商品详情页截图：这类图多为竖长条（宽高比 >2.5 或 <0.4），
        而正常实物照片接近正方形。用 PIL 从内存读取，避免中文路径问题。
        """
        try:
            with Image.open(io.BytesIO(content)) as im:
                w, h = im.size
            ratio = max(w, h) / max(min(w, h), 1)
            return ratio <= 2.5                     # 过滤极端长宽比的截图
        except Exception:
            return False

    def download_image(self, img_url):
        """
        下载单张图片：校验 Content-Type、按 MD5 去重、过滤商品截图后保存。
        返回 True 表示真正新增了一张。
        """
        try:
            response = self.session.get(
                img_url,
                headers={"Referer": "https://image.baidu.com/"},
                stream=True,
                timeout=15,
            )
            if response.status_code != 200:
                return False
            if "image" not in response.headers.get("Content-Type", ""):
                return False
            content = response.content
            if len(content) < 2048:                 # 过滤过小的缩略图/占位图
                return False
            if not self.is_good_photo(content):     # 过滤竖长条商品截图
                return False
            md5 = hashlib.md5(content).hexdigest()
            if md5 in self.hashes:                  # 内容重复，跳过
                return False
            self.hashes.add(md5)
            file_path = os.path.join(self.directory, f"{self.category}_{self.i}.jpg")
            with open(file_path, "wb") as f:
                f.write(content)
            self.i += 1
            return True
        except Exception:
            return False

    def run(self, max_pages=12):
        """分页采集直到达到目标数量或翻完 max_pages 页。"""
        print(f"开始爬取「{self.category}」图片...")
        print(f"  搜索词：{self.keyword} | 标题黑名单 {len(self.block_words)} 条 | 目标 {self.target_count} 张")
        filtered = 0
        for page in range(max_pages):
            if self.i - 1 >= self.target_count:
                break
            items = self.get_image_urls(page)
            if not items:
                print(f"  第 {page + 1} 页无有效链接，停止翻页")
                break
            for img_url, title in items:
                if self.i - 1 >= self.target_count:
                    break
                if self.download_image(img_url):
                    time.sleep(0.2)
                else:
                    filtered += 1
            time.sleep(1.0)
        print(f"「{self.category}」完成：下载 {self.i - 1} 张，过滤重复/无效 {filtered} 张")
        return self.i - 1


if __name__ == "__main__":
    TARGET = 150                                    # 每类目标张数
    for category, cfg in CATEGORY_CONFIG.items():
        save_dir = os.path.join("./stationery_images", category)
        spider = BaiduImageSpider(
            category=category,
            keyword=cfg["keyword"],
            block_words=cfg["block"],
            save_dir=save_dir,
            target_count=TARGET,
        )
        spider.run(max_pages=12)

    print("所有文具图片采集完成！图片保存在 ./stationery_images/ 目录下")
    print("提示：旧数据已备份在 ./stationery_images_before_clean/")
