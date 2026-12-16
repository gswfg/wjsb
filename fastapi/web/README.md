# 文具识别 Web · FastAPI 版

功能与 `stationery_recognition_web/backend`（Flask 版）一致，共用其 `data/app.db`、`models/` 和上传目录。

## 运行

```powershell
cd fastapi\web
..\..\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 5001
```

- 网站：http://127.0.0.1:5001
- 接口文档：http://127.0.0.1:5001/docs
- 管理员：admin / admin123

## 用 Postman 测试

1. 启动上面的服务
2. Postman → **Import** → 选择本目录的 `stationery_web.postman_collection.json`
3. 先点「登录（管理员）」——成功后 Postman 自动保存 session cookie
4. 再依次点「管理后台」「模型列表页」「图片识别」「识别历史」「意见反馈」
5. 「图片识别」需要在 Body → image 字段重新选择一张本地图片（项目 `images/` 下的原始图片）

> 注意：Postman 默认会自动跟随 303 跳转，登录成功后会返回管理后台页；
> 如果不跟随，状态码是 303、Location 是 /admin，同样算成功。


## 数据库：MySQL

FastAPI 网页版使用 MySQL（`fastapi/web/mysql_db.py`），Flask 版仍用 SQLite，两边互不影响。

- 默认连接：`127.0.0.1:3306`，用户 `root`，密码 `123456`，库名 `fastapi_db`
- 可在 `fastapi/mysql_config.py` 里改，或用环境变量覆盖：
  `MYSQL_HOST` / `MYSQL_PORT` / `MYSQL_USER` / `MYSQL_PASSWORD` / `MYSQL_DATABASE`
- 首次启动会自动建库、建表（users / records / feedback / logs）并初始化 admin / admin123

依赖：

```powershell
pip install pymysql cryptography
```

从旧 SQLite 迁移已有数据（账号、识别记录、日志）：

```powershell
cd fastapi
..\.venv\Scripts\python.exe migrate_sqlite_to_mysql.py
```

> 需要本机已安装并启动 MySQL 8.x。
