from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="文具商品管理 CRUD 接口", version="1.0.0")

# 模拟数据库（内存存储）：id 商品编号、name 商品名称、price 商品价格
fake_db = [
    {"id": 1, "name": "笔", "price": 5},
    {"id": 2, "name": "本子", "price": 3},
]


class Product(BaseModel):
    name: str
    price: float


class ProductUpdate(BaseModel):
    name: Optional[str] = None
    price: Optional[float] = None


@app.get("/")
def read_root():
    return {"message": "Welcome to FastAPI"}


# ---------- 老师课上的基础示例 ----------
@app.get("/list")
def read_list(q: Optional[str] = None):
    return {"q": q}


@app.get("/items/{item_id}")
def read_item(item_id: int, q: Optional[str] = None):
    return {"item_id": item_id, "q": q}


# ---------- 商品增删改查 ----------
@app.get("/products")
def list_products():
    """查询所有商品"""
    return {"code": 0, "data": fake_db}


@app.get("/products/{product_id}")
def get_product(product_id: int):
    """查询单个商品"""
    for item in fake_db:
        if item["id"] == product_id:
            return {"code": 0, "data": item}
    raise HTTPException(status_code=404, detail="商品不存在")


@app.post("/add")
def add_product(product: Product):
    """新增商品"""
    new_id = max((item["id"] for item in fake_db), default=0) + 1
    new_item = {"id": new_id, "name": product.name, "price": product.price}
    fake_db.append(new_item)
    return {"code": 0, "message": "添加成功", "data": new_item}


@app.put("/update/{product_id}")
def update_product(product_id: int, product: ProductUpdate):
    """修改商品"""
    for item in fake_db:
        if item["id"] == product_id:
            if product.name is not None:
                item["name"] = product.name
            if product.price is not None:
                item["price"] = product.price
            return {"code": 0, "message": "修改成功", "data": item}
    raise HTTPException(status_code=404, detail="商品不存在")


@app.delete("/delete/{product_id}")
def delete_product(product_id: int):
    """删除商品"""
    for index, item in enumerate(fake_db):
        if item["id"] == product_id:
            removed = fake_db.pop(index)
            return {"code": 0, "message": "删除成功", "data": removed}
    raise HTTPException(status_code=404, detail="商品不存在")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
