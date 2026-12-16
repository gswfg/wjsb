# FastAPI 商品管理增删改查练习（老师课堂内容）

## 项目结构（按老师要求）

```
fastapi/demo/
├── main.py        # 主程序入口
├── database.py    # 数据库连接配置（SQLAlchemy + MySQL）
├── models.py      # 数据表模型定义
├── schemas.py     # 数据验证模型（Pydantic）
├── crud.py        # 数据库增删改查操作
├── README.md
└── stationery_crud.postman_collection.json
```

## 依赖

```powershell
pip install fastapi "uvicorn[standard]" sqlalchemy pymysql cryptography
# 或使用 uv
uv add fastapi "uvicorn[standard]" sqlalchemy pymysql cryptography
```

## 运行

```powershell
cd fastapi\demo
..\..\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

启动后打开：

- 接口文档（自动生成）：http://127.0.0.1:8000/docs
- 另一份文档：http://127.0.0.1:8000/redoc

## 接口列表（标准 REST）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 根路径，返回欢迎信息 |
| GET | `/items?skip=0&limit=100` | 查询所有商品（支持分页） |
| GET | `/items/{item_id}` | 根据 ID 获取单个商品 |
| POST | `/items` | 新增商品 `{"name": "尺子", "price": 4}` |
| PUT | `/items/{item_id}` | 更新商品（需同时传 name、price） |
| DELETE | `/items/{item_id}` | 删除商品 |

## 示例

```powershell
# 查询所有
curl http://127.0.0.1:8000/items

# 分页
curl "http://127.0.0.1:8000/items?skip=0&limit=2"

# 查询单个
curl http://127.0.0.1:8000/items/1

# 新增
curl -X POST http://127.0.0.1:8000/items -H "Content-Type: application/json" -d "{\"name\": \"尺子\", \"price\": 4}"

# 更新
curl -X PUT http://127.0.0.1:8000/items/3 -H "Content-Type: application/json" -d "{\"name\": \"尺子\", \"price\": 6}"

# 删除
curl -X DELETE http://127.0.0.1:8000/items/3
```

> 数据保存在 MySQL 的 `items` 表里，重启服务不会丢。

## 用 Postman 测试

1. 先启动服务：`python -m uvicorn main:app --reload`（端口 8000）
2. Postman 左上角 **Import** → 选择本目录的 `stationery_crud.postman_collection.json`
3. 集合变量 `base_url` 默认是 `http://127.0.0.1:8000`，不需要改
4. 按顺序点 Send：查询所有 → 查询单个 → 404 → 分页 → 新增 → 修改 → 删除
   - 新增商品时，返回的 `id` 会自动存入变量 `item_id`
   - 修改、删除请求里的 `{{item_id}}` 会自动替换
5. 每个请求的 **Tests** 标签页有断言，绿色表示通过

也可以在 Postman 的 Collection → ... → **Run collection** 一键跑完整个集合。

## 数据库：MySQL

`models.py` 定义了 `Item` 模型，对应 MySQL 的 `items` 表（`id`、`name`、`price`）：

- 连接配置在 `database.py`：`mysql+pymysql://root:123456@localhost:3306/fastapi_db`
- 启动时 `Base.metadata.create_all(bind=engine)` 自动建表
- 需要 `pip install pymysql cryptography`，并保证 MySQL 服务已启动
- 库里已有两条数据（笔 5、本子 3），表为空时可以用 Postman 或 Navicat 手动插入
