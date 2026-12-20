# 文具图像分类系统

以“文具识别”为任务的图像分类项目：数据采集、清洗划分、CNN / ResNet18 / AlexNet / ResNet50 / ResNet101 训练、
知识蒸馏、桌面界面（Tkinter / PyQt5）、Web 端（FastAPI + MySQL + Vue 3，含图像识别与聊天助手），以及课堂练习“商品管理 CRUD”。

## 目录结构

```
文具分类/
├── README.md
├── 图像分类项目开发说明文档.md
├── 项目验收说明.md                    # 模型对比 / 系统功能 / 数据库 / 架构图 / 验收对照
├── 系统架构图.png
├── 模型对比实验.png
├── wj_recognition/                    # 识别（桌面）项目
│   ├── 1.data_download.py             # 图片采集
│   ├── 2.split_data.py                # 清洗 + 8:2 划分
│   ├── 3.train_*.py                   # CNN / ResNet18 / AlexNet / ResNet50 / ResNet101 训练
│   ├── 4.classifier_ui.py             # Tkinter 本地图片识别
│   ├── 5.classifier_camera_ui.py      # Tkinter 摄像头识别
│   ├── 6.distillation_*.py            # 知识蒸馏
│   ├── 7.distillation_predictor.py    # 多模型 + 集成预测（Tkinter）
│   ├── 8.pyqt5_classifier.py          # PyQt5 多模型对比界面
│   ├── single_data_download.py        # 单类别爬虫
│   ├── user_info.txt、拓展.txt
│   ├── requirements.txt
│   ├── images/                        # 演示图片
│   ├── models/                        # 模型权重（本地生成，部分未入库）
│   ├── stationery_images/             # 原始图片（未入库）
│   ├── stationery_images_split/       # train / test（未入库）
│   ├── fastapi/demo/                  # 课堂练习：商品 CRUD（FastAPI + MySQL + Vue）
│   └── .venv/                         # 本地虚拟环境（未入库）
└── wj_recognition_web/                # Web 项目
    ├── README.md
    ├── backend/                       # FastAPI 模块化后端
    │   ├── main.py / config.py / database.py / models.py / schemas.py
    │   ├── security.py / deps.py / seed.py
    │   ├── routers/                   # auth / predict / records / profile / feedback / admin
    │   ├── services/                  # predictor_service / predictor / helpers
    │   ├── media/                     # 上传图片（运行时生成，未入库）
    │   ├── data/                      # 默认模式等运行数据（未入库）
    │   ├── .env.example / init_db.sql / requirements.txt
    └── frontend/                      # Vue 3 + Vue Router + Axios
        ├── index.html / package.json / vite.config.js
        └── src/                       # App.vue / router.js / store.js / views/
```

## 环境

```powershell
cd wj_recognition
python -m venv .venv
.\.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install numpy pillow opencv-python requests matplotlib tqdm flask
pip install fastapi "uvicorn[standard]" python-multipart pymysql cryptography sqlalchemy python-dotenv
# Vue 前端还需要 Node.js（npm）
```

## 运行

### 识别（桌面端，脚本都在 wj_recognition 下）

```powershell
cd wj_recognition
.\.venv\Scripts\python.exe 1.data_download.py      # 采集（已有数据可跳过）
.\.venv\Scripts\python.exe 2.split_data.py          # 清洗并划分
.\.venv\Scripts\python.exe 3.train_cnn.py
.\.venv\Scripts\python.exe 3.train_resnet101.py     # ResNet101 预训练微调（可选）
.\.venv\Scripts\python.exe 4.classifier_ui.py
.\.venv\Scripts\python.exe 5.classifier_camera_ui.py
.\.venv\Scripts\python.exe 7.distillation_predictor.py
.\.venv\Scripts\python.exe 8.pyqt5_classifier.py
```

### Web 端（FastAPI + Vue）

```powershell
# 后端（5001，已构建好的 Vue 页面由它托管）
cd wj_recognition_web\backend
..\..\wj_recognition\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 5001
# 浏览器打开 http://127.0.0.1:5001；接口文档 http://127.0.0.1:5001/docs

# 也可以直接运行入口脚本（不用记 uvicorn 命令）
..\..\wj_recognition\.venv\Scripts\python.exe app.py
```

默认端口 5001；要换端口可先 `$env:WEB_PORT="5002"`，让手机访问可 `$env:WEB_HOST="0.0.0.0"`。

```powershell
# 前端开发（可选，5174，/api 代理到 5001）
cd wj_recognition_web\frontend
npm install
npm run dev
npm run build     # 生成 dist，后端自动托管
```

- 数据库：MySQL `127.0.0.1:3306`，root / 123456，库 `fastapi_db`（配置见 `backend/config.py` 与 `.env`）
- 管理员：admin / admin123；普通用户可注册

### 商品管理练习（课堂，FastAPI + MySQL + Vue）

```powershell
cd wj_recognition\fastapi\demo
..\..\.venv\Scripts\python.exe -m uvicorn main:app --reload      # 8000
cd frontend
npm run dev                                                          # 5173
```

接口：`GET/POST /items`、`GET/PUT/DELETE /items/{id}`，Swagger 在 http://127.0.0.1:8000/docs 。

## Web 功能

**用户端（6 个功能模块）**：

1. **图像识别**：一次多选图片（最多 30 张，缩略图切换/移除）或摄像头拍照加入列表，批量依次识别；十种模式（四层 CNN 教师/学生、ResNet18 教师/学生、AlexNet 教师/学生、ResNet50 微调/从零、ResNet101 微调、加权集成）；批量结果汇总与单张类别、置信度、概率分布；结果卡片内可直接纠错（「识别错了？点这里纠错」→ 选正确类别 + 填写说明 → 提交，写入反馈表与操作日志，管理员确认后下次识别同一张 / 相似图自动套用正确类别）
2. **聊天助手**：上传图片识别 6 类文具，或输入文字提问（杯子为非文具干扰项）；识别结果卡片可就地纠错（选正确类别 + 补充说明，提交后进反馈表，不改动原始识别记录）。纠错同时记住这张图的感知哈希，管理端在「纠错记忆」里确认生效后，之后识别同一张或相似图会自动套用纠正类别；可撤销、恢复或删除。
3. **识别历史**：分页、删除、类别统计
4. **意见反馈**：提交 / 查看处理状态
5. **个人中心**：识别统计、修改密码
6. **文具商城**（`/shop`）：按文具类别筛选 / 搜索商品，购物车、提交订单、模拟支付 / 取消、我的订单；演示商城，不产生真实交易

另含注册 / 登录 / 退出。登录页有「记住我」开关，默认不记住（关闭浏览器后需重新登录），勾选后 7 天内免登录。登录前的页面和首页都有可拖动的文具轮播，点击卡片可查看该类文具的介绍与识别提示。

商城接口：`GET /api/shop/products`、`GET/POST/PUT/DELETE /api/shop/cart`、`GET/POST /api/shop/orders`、`POST /api/shop/orders/{id}/pay|cancel`。

**管理员端**：数据看板（用户数 / 识别数 / 今日识别 / 待处理反馈 / 商城订单与销售额 / 类别分布 / 最近记录）；商品管理（改价格 / 库存 / 名称 / 上下架）；
用户管理（搜索 / 启用停用 / 重置密码 / 删除）；识别记录（筛选 / 分页 / 导出 CSV / 删除）；
模型管理（查看九套模型、设置默认模式、上传替换、删除模型文件）；反馈管理（标记处理 / 删除）；操作日志。

## 账号

| 用途 | 账号 | 密码 |
|---|---|---|
| 桌面端（4/5/7/8、user_info.txt） | admin / user | 123456 |
| Web 管理员 | admin | admin123 |
| Web 普通用户 | 自行注册（已有 testuser / fauser=123456、gsw=1234） | — |
| MySQL / Navicat | root | 123456 |

## 文档与验收材料

- [项目验收说明.md](项目验收说明.md)：模型介绍、模型对比实验、系统功能、数据库表、架构图、验收对照
- `系统架构图.png`、`模型对比实验.png`

## 数据说明

原始图片与划分后的数据体积较大，未纳入 Git。
运行 `wj_recognition\1.data_download.py` 与 `2.split_data.py` 可重新生成。
ResNet101 微调权重（约 163 MB）也未纳入 Git，运行 `wj_recognition\3.train_resnet101.py` 生成。
