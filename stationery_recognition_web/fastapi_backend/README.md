# 文具识别 Web · FastAPI 版

功能与 `../backend`（Flask 版）一致，共用 `../backend/data/app.db`、`../../models/` 和上传目录。

## 运行

```powershell
cd stationery_recognition_web\fastapi_backend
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
