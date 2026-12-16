import os
import sys
from typing import Optional

import pymysql
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mysql_config import (MYSQL_HOST, MYSQL_PORT, MYSQL_USER,
                          MYSQL_PASSWORD, MYSQL_DATABASE)  # noqa: E402

app = FastAPI(title="文具商品管理 CRUD 接口（MySQL）", version="1.0.0")


def connect(with_db=True):
    kwargs = dict(host=MYSQL_HOST, port=MYSQL_PORT, user=MYSQL_USER,
                  password=MYSQL_PASSWORD, charset='utf8mb4',
                  cursorclass=pymysql.cursors.DictCursor, autocommit=True)
    if with_db:
        kwargs['database'] = MYSQL_DATABASE
    return pymysql.connect(**kwargs)


def init_db():
    """建库、建表，并插入两条初始商品"""
    conn = pymysql.connect(host=MYSQL_HOST, port=MYSQL_PORT, user=MYSQL_USER,
                           password=MYSQL_PASSWORD, charset='utf8mb4', autocommit=True)
    try:
        with conn.cursor() as cur:
            cur.execute("CREATE DATABASE IF NOT EXISTS `%s` CHARACTER SET utf8mb4 "
                        "COLLATE utf8mb4_unicode_ci" % MYSQL_DATABASE)
    finally:
        conn.close()

    conn = connect()
    try:
        with conn.cursor() as cur:
            cur.execute("""
            CREATE TABLE IF NOT EXISTS products (
                id INT AUTO_INCREMENT PRIMARY KEY,
                name VARCHAR(100) NOT NULL,
                price DOUBLE NOT NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """)
            cur.execute("SELECT COUNT(*) AS c FROM products")
            if cur.fetchone()['c'] == 0:
                cur.execute("INSERT INTO products (name, price) VALUES (%s, %s)", ("笔", 5))
                cur.execute("INSERT INTO products (name, price) VALUES (%s, %s)", ("本子", 3))
    finally:
        conn.close()


init_db()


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


# ---------- 商品增删改查（MySQL） ----------
@app.get("/products")
def list_products():
    conn = connect()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM products ORDER BY id")
            return {"code": 0, "data": list(cur.fetchall())}
    finally:
        conn.close()


@app.get("/products/{product_id}")
def get_product(product_id: int):
    conn = connect()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM products WHERE id = %s", (product_id,))
            item = cur.fetchone()
    finally:
        conn.close()
    if item is None:
        raise HTTPException(status_code=404, detail="商品不存在")
    return {"code": 0, "data": item}


@app.post("/add")
def add_product(product: Product):
    conn = connect()
    try:
        with conn.cursor() as cur:
            cur.execute("INSERT INTO products (name, price) VALUES (%s, %s)",
                        (product.name, product.price))
            new_id = cur.lastrowid
            cur.execute("SELECT * FROM products WHERE id = %s", (new_id,))
            new_item = cur.fetchone()
    finally:
        conn.close()
    return {"code": 0, "message": "添加成功", "data": new_item}


@app.put("/update/{product_id}")
def update_product(product_id: int, product: ProductUpdate):
    conn = connect()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM products WHERE id = %s", (product_id,))
            item = cur.fetchone()
            if item is None:
                raise HTTPException(status_code=404, detail="商品不存在")
            name = product.name if product.name is not None else item['name']
            price = product.price if product.price is not None else item['price']
            cur.execute("UPDATE products SET name = %s, price = %s WHERE id = %s",
                        (name, price, product_id))
            cur.execute("SELECT * FROM products WHERE id = %s", (product_id,))
            updated = cur.fetchone()
    finally:
        conn.close()
    return {"code": 0, "message": "修改成功", "data": updated}


@app.delete("/delete/{product_id}")
def delete_product(product_id: int):
    conn = connect()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM products WHERE id = %s", (product_id,))
            item = cur.fetchone()
            if item is None:
                raise HTTPException(status_code=404, detail="商品不存在")
            cur.execute("DELETE FROM products WHERE id = %s", (product_id,))
    finally:
        conn.close()
    return {"code": 0, "message": "删除成功", "data": item}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
