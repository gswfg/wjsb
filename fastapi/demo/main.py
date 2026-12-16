from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy.orm import Session

import crud
import models
from database import Base, SessionLocal, engine, get_db
from schemas import ProductCreate, ProductOut, ProductUpdate


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时建表；表为空时插入两条初始商品"""
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        if db.query(models.Product).count() == 0:
            db.add(models.Product(name='笔', price=5))
            db.add(models.Product(name='本子', price=3))
            db.commit()
    finally:
        db.close()
    yield


app = FastAPI(title='文具商品管理 CRUD 接口（FastAPI + MySQL）', version='2.0.0', lifespan=lifespan)


@app.get('/')
def read_root():
    return {'message': 'Welcome to FastAPI'}


# ---------- 老师课上的基础示例 ----------
@app.get('/list')
def read_list(q: Optional[str] = None):
    return {'q': q}


@app.get('/items/{item_id}')
def read_item(item_id: int, q: Optional[str] = None):
    return {'item_id': item_id, 'q': q}


# ---------- 商品增删改查 ----------
@app.get('/products')
def list_products(db: Session = Depends(get_db)):
    """查询所有商品"""
    items = crud.get_products(db)
    return {'code': 0, 'data': [ProductOut.model_validate(x).model_dump() for x in items]}


@app.get('/products/{product_id}')
def get_product(product_id: int, db: Session = Depends(get_db)):
    """查询单个商品"""
    item = crud.get_product(db, product_id)
    if item is None:
        raise HTTPException(status_code=404, detail='商品不存在')
    return {'code': 0, 'data': ProductOut.model_validate(item).model_dump()}


@app.post('/add')
def add_product(product: ProductCreate, db: Session = Depends(get_db)):
    """新增商品"""
    item = crud.create_product(db, product)
    return {'code': 0, 'message': '添加成功',
            'data': ProductOut.model_validate(item).model_dump()}


@app.put('/update/{product_id}')
def update_product(product_id: int, product: ProductUpdate, db: Session = Depends(get_db)):
    """修改商品"""
    item = crud.update_product(db, product_id, product)
    if item is None:
        raise HTTPException(status_code=404, detail='商品不存在')
    return {'code': 0, 'message': '修改成功',
            'data': ProductOut.model_validate(item).model_dump()}


@app.delete('/delete/{product_id}')
def delete_product(product_id: int, db: Session = Depends(get_db)):
    """删除商品"""
    item = crud.delete_product(db, product_id)
    if item is None:
        raise HTTPException(status_code=404, detail='商品不存在')
    return {'code': 0, 'message': '删除成功',
            'data': ProductOut.model_validate(item).model_dump()}


if __name__ == '__main__':
    import uvicorn
    uvicorn.run('main:app', host='127.0.0.1', port=8000, reload=True)
