# 文具图像识别 · FastAPI + Vue 版

结构（与识别项目同级）：

```
wj_recognition_web/
├── README.md
├── stationery_web.postman_collection.json
├── backend/                 # FastAPI 模块化后端
│   ├── main.py / config.py / database.py / models.py / schemas.py
│   ├── security.py / deps.py / seed.py
│   ├── routers/             # auth / predict / chat / records / profile / feedback / admin / shop
│   ├── services/            # predictor_service / predictor / helpers
│   ├── media/               # 上传图片（运行时生成）
│   ├── data/                # 默认模式等运行数据
│   ├── .env.example         # 环境变量示例（.env 不入库）
│   ├── init_db.sql / requirements.txt
└── frontend/                # Vue 3 + Vue Router + Axios
    ├── index.html / package.json / vite.config.js
    ├── public/              # showcase（轮播图）/ products（商品图）
    └── src/                 # App.vue / router.js / store.js / style.css / views/ components/ data/
```

## 运行

```powershell
# 后端（5001，已构建好的 Vue 页面由它托管）
cd wj_recognition_web\backend
..\..\wj_recognition\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 5001
```

打开 http://127.0.0.1:5001 ，接口文档 http://127.0.0.1:5001/docs 。管理员 `admin / admin123`。

也可以直接运行 `app.py` 启动：

```powershell
cd wj_recognition_web\backend
..\..\wj_recognition\.venv\Scripts\python.exe app.py
```

默认端口 5001；可用环境变量改：`$env:WEB_PORT="5002"`、`$env:WEB_HOST="0.0.0.0"`。


### 前端开发（可选）

```powershell
cd wj_recognition_web\frontend
npm install
npm run dev       # http://127.0.0.1:5174，/api、/uploads 代理到 5001
npm run build     # 生成 dist，后端自动托管
```

## 用户端功能（6 个模块）

1. **图像识别**（`/`）：支持一次选择多张图片（最多 30 张）依次识别，或摄像头拍照加入列表；缩略图切换/移除、批量汇总与单张概率分布，10 种预测模式；识别结果卡片内可就地纠错（`POST /api/predict/correct`，写入反馈表与操作日志，管理端确认后同一张图再识别自动套用正确类别）
2. **聊天助手**（`/chat`）：上传图片识别，或输入文字提问（`POST /api/chat`）；识别结果可就地纠错（`POST /api/chat/correct`，写入反馈表，不改动原始识别记录）。纠错会记住图片感知哈希，管理端确认后（`GET/PUT /api/admin/corrections`）同一张图再识别自动套用正确类别，可撤销/恢复。
3. **识别历史**（`/history`）：分页、删除、统计
4. **意见反馈**（`/feedback`）：提交与查看
5. **个人中心**（`/profile`）：统计、修改密码
6. **文具商城**（`/shop`）：按类别筛选 / 搜索商品，加入购物车、提交订单、模拟支付 / 取消、我的订单（演示商城，不产生真实交易）

登录页、注册页和首页都有可拖动的弧形文具轮播；点击卡片可查看该类文具的介绍、常见种类和识别提示。登录页的「记住我」默认关闭，只保留浏览器会话；勾选后写入 7 天有效的签名 Cookie，退出登录时清除。

商城接口：`GET /api/shop/products`、`GET/POST /api/shop/cart`、`PUT/DELETE /api/shop/cart/{id}`、`POST /api/shop/orders`、`GET /api/shop/orders`、`POST /api/shop/orders/{id}/pay`、`POST /api/shop/orders/{id}/cancel`。

## 数据库

MySQL：`127.0.0.1:3306`，用户 `root`，密码 `123456`，库 `fastapi_db`（`config.py` / `.env` 可改，见 `.env.example`）。
表：`users`、`records`、`feedback`、`logs`、`corrections`、`products`、`cart_items`、`orders`、`order_items`；启动时 `seed.py` 自动建表、初始化管理员，并在商品表为空时写入 18 件演示商品。

## 管理员端

- 数据看板：用户数、识别数、今日识别、待处理反馈、商城订单与销售额、类别分布、最近记录
- 商品管理：修改名称 / 价格 / 库存，上架 / 下架（`GET /api/admin/products`、`PUT /api/admin/products/{id}`）
- 用户管理：搜索、启用/禁用、重置密码、删除
- 识别记录：筛选、分页、导出 CSV、删除（同时清理图片）
- 模型管理：查看模型、设置默认模式、上传替换、删除模型文件
- 反馈管理：标记已处理、删除
- 操作日志

## 用 Postman 测试

1. 启动服务（5001）
2. Postman → Import → 选本目录的 `stationery_web.postman_collection.json`
3. 先点「登录（管理员）」，Postman 自动保存 session cookie
4. 再测试模型、识别、聊天助手（`/api/chat`）、记录、个人中心、反馈、管理后台接口
5. 「图片识别」需在 Body 的 image 字段重新选一张本地图片（项目 `wj_recognition/images/` 下）
