
import os

# 保证从任意目录启动都能找到数据与模型
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import re
import json
import time
from io import BytesIO

import requests
from PIL import Image


CLASSES = ["订书机", "笔", "本子", "尺子", "橡皮", "杯子"]


SAVE_ROOT = "./stationery_images"

BAIDU_URL = "https://image.baidu.com/search/acjson"


RN = 30
MAX_PAGES = 9


HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
    "Referer": "https://image.baidu.com/",
    "X-Requested-With": "XMLHttpRequest",
    "Accept": "text/plain, */*; q=0.01",
    "Accept-Language": "zh-CN,zh;q=0.9",
}

# 每页之间、每张图片之间的间隔，避免请求过快被限流
PAGE_SLEEP = 1.5
IMAGE_SLEEP = 0.3

# 被判 antiFlag 时的重试次数和等待时间
MAX_RETRY = 3
RETRY_SLEEP = 5

# 图片地址字段的优先级：
# 老师原代码用 thumburl / objurl；这里把新旧两种大小写都列上，取到第一个非空的就用。
URL_FIELDS = ("thumbURL", "thumbUrl", "thumburl",
              "objURL", "objUrl", "objurl",
              "middleURL", "hoverURL")


# ==================== 2. 工具函数 ====================

def fix_image_url(url):
    """
    修复图片链接（老师原有函数）：
    1. 空链接直接返回空字符串；
    2. 以 // 开头的补全 https:；
    3. 没有协议的补全 https://；
    4. http:// 强制改成 https://。
    """
    if not url:
        return ""

    url = url.strip()
    if not url:
        return ""

    if url.startswith("//"):
        url = "https:" + url
    elif not re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", url):
        url = "https://" + url

    if url.lower().startswith("http://"):
        url = "https://" + url[len("http://"):]

    return url


# ==================== 3. 爬虫类（保持老师的类名和方法名） ====================

class BaiduImageSpider:
    """百度图片爬虫：下载一个类别的图片到 save_dir"""

    def __init__(self, keyword, save_dir, rn=RN):
        self.keyword = keyword            # 搜索关键词，也是图片名前缀（老师代码里叫 word）
        self.save_dir = save_dir          # 该类别的保存目录
        self.rn = rn                      # 每页条数
        self.i = 1                        # 成功下载的图片编号，老师代码从 1 开始
        self.success_count = 0            # 成功下载数量
        self.session = requests.Session()
        self.session.headers.update(HEADERS)

        # 先访问一次首页拿 BAIDUID Cookie。
        # 不拿 Cookie 直接请求 acjson，很容易返回 {"antiFlag":1,"message":"Forbid spider access"}
        try:
            self.session.get("https://image.baidu.com/",
                             headers={"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"},
                             timeout=15)
        except requests.RequestException as error:
            print("[警告] 访问百度图片首页失败（%s），继续尝试直接请求接口" % error)

        # 目录不存在时自动创建（沿用老师的 os.makedirs 写法）
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

    @staticmethod
    def _pick_image_list(data):
        """从 data 字典里取出图片列表，兼容不同版本的字段名"""
        for key in ("images", "listData", "data", "result"):
            value = data.get(key)
            if isinstance(value, list):
                return value
        return []

    def get_image_urls(self, pn):
        """
        请求一页数据并解析图片链接。
        参数 pn：起始偏移量，取 0、30、60 ...（不是页码）
        返回：图片链接列表，失败时返回空列表
        """
        params = {
            "tn": "resultjson_com",   # 必需：要求返回 JSON
            "word": self.keyword,     # 必需：中文由 requests 自动 URL 编码
            "pn": pn,                 # 必需：起始偏移量
            "rn": self.rn,            # 必需：每页条数
            "ala": 0,                 # 实测必需：新版接口校验标记
            "nojc": 0,                # 实测必需：新版接口校验标记
            "newReq": 1,              # 实测必需：声明新请求，缺失会返回 antiFlag
            "ipn": "rj",
            "ct": "201326592",
            "is": "",
            "fp": "result",
            "cl": "2",
            "lm": "-1",
            "ie": "utf-8",
            "oe": "utf-8",
            # 注意：gsm 已删除（原代码 gsm=hex(pn)[2:] 是错的，服务端只当统计字段）
        }

        for attempt in range(1, MAX_RETRY + 1):
            try:
                response = self.session.get(BAIDU_URL, params=params, timeout=15)
                response.raise_for_status()
            except requests.RequestException as error:
                print("[错误] pn=%s 第 %d 次请求失败：%s" % (pn, attempt, error))
                time.sleep(RETRY_SLEEP)
                continue

            text = response.text.strip()
            if not text:
                print("[错误] pn=%s 第 %d 次返回内容为空，可能是被识别成非浏览器请求"
                      % (pn, attempt))
                time.sleep(RETRY_SLEEP)
                continue

            # 先解析 JSON
            try:
                result = json.loads(text)
            except json.JSONDecodeError as error:
                print("[错误] pn=%s 返回的不是 JSON：%s" % (pn, error))
                print("        返回内容前 200 个字符：%s" % text[:200])
                return []

            if not isinstance(result, dict):
                print("[错误] pn=%s 返回结构异常：type=%s" % (pn, type(result)))
                return []

            # 先判断 antiFlag，被拦截时不继续解析，等一会儿重试
            if "antiFlag" in result:
                print("[拦截] pn=%s 第 %d 次被拦截（antiFlag=%s），%d 秒后重试"
                      % (pn, attempt, result.get("antiFlag"), RETRY_SLEEP))
                time.sleep(RETRY_SLEEP)
                continue

            # data 可能是列表，也可能是字典（百度改版后是字典，图片在 data["images"] 里）
            data = result.get("data")
            if isinstance(data, dict):
                has_more = data.get("hasMore", 1)
                data = self._pick_image_list(data)
                if not data:
                    print("[信息] pn=%s 没有更多数据（hasMore=%s）" % (pn, has_more))
                    return []

            if not isinstance(data, list):
                print("[错误] pn=%s data 结构异常：type=%s" % (pn, type(data)))
                return []

            image_urls = []
            for item in data:
                if not isinstance(item, dict):
                    continue

                # 依次尝试各个图片地址字段，取第一个非空的
                image_url = ""
                for key in URL_FIELDS:
                    image_url = fix_image_url(item.get(key, ""))
                    if image_url:
                        break

                # 有些数据把地址放在 replaceUrl 列表里
                if not image_url:
                    for replace_item in item.get("replaceUrl") or []:
                        if isinstance(replace_item, dict):
                            image_url = fix_image_url(replace_item.get("objurl", ""))
                            if image_url:
                                break

                if not image_url:
                    # 缺少有效地址时跳过并记录，不能让程序中断
                    print("[跳过] pn=%s 有一条数据没有有效图片地址" % pn)
                    continue

                image_urls.append(image_url)

            print("[信息] pn=%s 解析到 %d 个图片链接" % (pn, len(image_urls)))
            if not image_urls:
                time.sleep(RETRY_SLEEP)
                continue
            return image_urls

        print("[失败] pn=%s 重试 %d 次仍未取到图片链接" % (pn, MAX_RETRY))
        return []

    def download_image(self, image_url):
        """
        下载单张图片（沿用老师的方法名）。
        返回 True 表示下载成功，False 表示失败。
        """
        try:
            # stream=True：分块下载，避免大图一次性读进内存
            response = self.session.get(image_url, headers=HEADERS, timeout=20, stream=True)

            # 1) 校验 HTTP 状态码
            if response.status_code != 200:
                print("[失败] 状态码 %s：%s" % (response.status_code, image_url))
                response.close()
                return False

            # 2) 校验 Content-Type，防止把 html / json 存成 jpg
            content_type = response.headers.get("Content-Type", "").lower()
            if "image" not in content_type:
                print("[失败] Content-Type=%s：%s" % (content_type or "空", image_url))
                response.close()
                return False

            # 3) 分块写入内存
            content = b""
            for chunk in response.iter_content(chunk_size=1024):
                if chunk:
                    content += chunk
            response.close()

            if len(content) < 3 * 1024:
                print("[失败] 图片数据太小（%d 字节）：%s" % (len(content), image_url))
                return False

            # 4) 用 PIL 再校验一次，打不开的坏图直接丢弃
            try:
                with Image.open(BytesIO(content)) as img:
                    img.load()
            except Exception as error:
                print("[失败] 图片无法打开（%s）：%s" % (error, image_url))
                return False

            # 5) 保存，文件名沿用老师的命名方式：关键词_编号.jpg
            image_path = os.path.join(self.save_dir, "%s_%d.jpg" % (self.keyword, self.i))
            with open(image_path, "wb") as file:
                file.write(content)

            # 6) 只有真正保存成功后才递增编号和成功数量
            self.i += 1
            self.success_count += 1
            print("[成功] %s（%d KB）" % (image_path, len(content) // 1024))
            return True

        except requests.RequestException as error:
            # 不静默 pass，打印失败原因和 URL，方便排查“下载 0 张”
            print("[异常] 请求失败（%s）：%s" % (error, image_url))
            return False
        except OSError as error:
            print("[异常] 写文件失败（%s）：%s" % (error, image_url))
            return False

    def run(self, max_pages=MAX_PAGES):
        """爬取指定类别的图片（沿用老师的 run 方法，只是把页数调大）"""
        for page in range(max_pages):
            pn = page * self.rn        # pn 是偏移量：0、30、60 ...
            image_urls = self.get_image_urls(pn)

            # 某一页获取不到链接时停止翻页
            if not image_urls:
                print("[停止] pn=%s 没有获取到图片链接，结束【%s】的翻页" % (pn, self.keyword))
                break

            for image_url in image_urls:
                self.download_image(image_url)
                time.sleep(IMAGE_SLEEP)

            time.sleep(PAGE_SLEEP)

        print("[完成]【%s】共成功下载 %d 张，保存在 %s"
              % (self.keyword, self.success_count, self.save_dir))
        return self.success_count


# ==================== 4. 主函数 ====================

if __name__ == "__main__":
    print("=" * 60)
    print("开始下载文具图片，每个类别连续爬取 %d 页（pn=0,30,...,%d）"
          % (MAX_PAGES, (MAX_PAGES - 1) * RN))
    print("=" * 60)

    all_count = 0
    class_counts = {}
    for class_name in CLASSES:
        save_dir = os.path.join(SAVE_ROOT, class_name)
        print("\n---------- 正在爬取：%s ----------" % class_name)
        spider = BaiduImageSpider(class_name, save_dir)
        class_count = spider.run()
        class_counts[class_name] = class_count
        all_count += class_count

    print("\n" + "=" * 60)
    print("全部类别下载完成，共下载 %d 张原始图片" % all_count)
    for class_name in CLASSES:
        print("  %-6s 成功下载 %d 张" % (class_name, class_counts[class_name]))
    print("下一步运行：python 2.split_data.py（数据清洗 + 8:2 划分）")
    print("=" * 60)
