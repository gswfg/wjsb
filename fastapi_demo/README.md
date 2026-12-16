# FastAPI 商品管理增删改查练习（老师课堂内容）

## 依赖

```powershell
pip install fastapi "uvicorn[standard]"
# 或使用 uv
uv add fastapi "uvicorn[standard]"
```

## 运行

```powershell
cd fastapi_demo
..\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

启动后打开：

- 接口文档（自动生成）：http://127.0.0.1:8000/docs
- 另一份文档：http://127.0.0.1:8000/redoc

## 接口列表

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 根路径，返回欢迎信息 |
| GET | `/list?q=xxx` | 查询参数示例，原样返回 q |
| GET | `/items/{item_id}?q=xxx` | 路径参数示例 |
| GET | `/products` | 查询所有商品 |
| GET | `/products/{id}` | 查询单个商品 |
| POST | `/add` | 新增商品 `{"name": "尺子", "price": 4}` |
| PUT | `/update/{id}` | 修改商品（name / price 可只传一个） |
| DELETE | `/delete/{id}` | 删除商品 |

## 示例

```powershell
# 查询
curl http://127.0.0.1:8000/products

# 新增
curl -X POST http://127.0.0.1:8000/add -H "Content-Type: application/json" -d "{\"name\": \"尺子\", \"price\": 4}"

# 修改
curl -X PUT http://127.0.0.1:8000/update/3 -H "Content-Type: application/json" -d "{\"price\": 6}"

# 删除
curl -X DELETE http://127.0.0.1:8000/delete/3
```

> 数据存在内存 `fake_db` 中，重启服务后恢复为初始两条（笔、本子）。
