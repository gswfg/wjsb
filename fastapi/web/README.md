# 文具图像识别 · FastAPI + Vue 版

按老师最终项目的结构做成：**模块化 FastAPI 后端 + Vue 3 前端**，数据库用 MySQL。

## 目录结构

```
fastapi/web/
├── main.py                 # 主程序入口（注册路由、session、托管前端）
├── config.py               # 路径 / MySQL / 模型配置（支持 .env）
├── database.py             # SQLAlchemy 连接（engine / SessionLocal / Base / get_db）
├── deps.py                 # 依赖：当前用户、管理员校验
├── models.py               # 数据表模型（users / records / feedback / logs）
├── schemas.py              # Pydantic 请求模型
├── security.py             # 密码哈希与校验
├── seed.py                 # 启动时建表、初始化管理员
├── routers/                # 接口路由
│   ├── auth.py             # 登录 / 注册 / 退出 / 当前用户
│   ├── predict.py          # 模型列表 / 图片识别
│   ├── records.py          # 我的识别记录
│   ├── profile.py          # 个人中心 / 修改密码
│   ├── feedback.py         # 意见反馈
│   └── admin.py            # 管理员全部接口
├── services/               # 预测服务、公共函数
├── frontend/               # Vue 3 + Vue Router + Axios 前端
├── .env.example            # 环境变量示例（.env 不提交）
├── init_db.sql             # 建库建表 SQL（备用）
├── requirements.txt
└── stationery_web.postman_collection.json
```

## 运行

```powershell
# 启动后端（已构建好的 Vue 页面由它托管）
cd fastapi\web
..\..\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 5001
```

打开 http://127.0.0.1:5001 ，接口文档 http://127.0.0.1:5001/docs 。

管理员：`admin / admin123`。

### 前端开发（可选）

```powershell
cd fastapi\web\frontend
npm install       # 第一次需要
npm run dev       # http://127.0.0.1:5174，/api 和 /uploads 代理到 5001
npm run build     # 生成 dist，后端自动托管
```

## 数据库

MySQL：`127.0.0.1:3306`，用户 `root`，密码 `123456`，库 `fastapi_db`。
可在 `.env` 里改（见 `.env.example`）；默认已能直接用。

- 启动时 `seed.py` 自动建表并初始化管理员
- 表：`users`、`records`、`feedback`、`logs`
- Navicat 直接连上面的地址即可

## 接口（JSON）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/auth/login` | 登录 `{username, password}` |
| POST | `/api/auth/register` | 注册 |
| POST | `/api/auth/logout` | 退出 |
| GET | `/api/auth/me` | 当前用户 |
| GET | `/api/models` | 9 种模式 + 模型信息 |
| POST | `/api/predict` | 识别（multipart：mode + image / image_data） |
| GET | `/api/records` | 我的识别记录（分页 + 统计） |
| DELETE | `/api/records/{id}` | 删除我的记录 |
| GET | `/api/profile` | 个人中心统计 |
| POST | `/api/profile/password` | 修改密码 |
| GET/POST | `/api/feedback` | 我的反馈 / 提交反馈 |
| GET | `/api/admin/*` | 管理员：看板/用户/记录/模型/反馈/日志/CSV 导出 |

## 用 Postman 测试

1. 启动服务（5001）
2. Postman → **Import** → 选本目录的 `stationery_web.postman_collection.json`
3. 先点「登录（管理员）」，Postman 会自动保存 session cookie
4. 再依次测试模型、识别、记录、个人中心、反馈、管理后台接口
5. 「图片识别」需要在 Body 的 image 字段重新选一张本地图片
