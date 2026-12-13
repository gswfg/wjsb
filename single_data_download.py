import os

# 保证从任意目录启动都能找到数据与模型
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import importlib.util

# 复用 1.data_download.py 里的爬虫类，只爬一个类别，方便单独调试
_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    'data_download', os.path.join(_here, '1.data_download.py'))
data_download = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(data_download)

# 只爬这一个类别
KEYWORD = '订书机'
MAX_PAGES = 10

if __name__ == '__main__':
    save_dir = os.path.join('./stationery_images', KEYWORD)
    print(f'开始单独爬取【{KEYWORD}】，最多 {MAX_PAGES} 页')
    spider = data_download.BaiduImageSpider(KEYWORD, save_dir)
    spider.run(max_pages=MAX_PAGES)
    print(f'【{KEYWORD}】单独爬取结束，保存在 {save_dir}')
