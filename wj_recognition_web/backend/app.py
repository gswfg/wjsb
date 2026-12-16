"""直接启动入口：在 backend 目录运行 python app.py 即可启动网页版。

核心代码仍在 main.py，本文件只负责调用 uvicorn 启动。
"""

import os

import uvicorn

from main import app

if __name__ == '__main__':
    host = os.environ.get('WEB_HOST', '127.0.0.1')
    port = int(os.environ.get('WEB_PORT', '5001'))
    print('文具图像识别（FastAPI + Vue）启动中...')
    print(f'网站：http://{host}:{port}')
    print('接口文档：' + f'http://{host}:{port}/docs')
    print('管理员账号：admin / admin123')
    print('按 Ctrl+C 停止')
    uvicorn.run(app, host=host, port=port)
