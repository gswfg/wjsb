from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

import crud
import models
import schemas
from database import engine, get_db

models.Base.metadata.create_all(bind=engine)

app = FastAPI(title='文具商品管理系统',
              description='基于 FastAPI + MySQL 的文具商品管理 API',
              version='1.0.0')

# 允许 Vue 前端（5173）跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)


@app.get('/')
def read_root():
    return {'message': 'Welcome to FastAPI'}


# ---------- 查询 ----------
@app.get('/items', response_model=list[schemas.ItemResponse])
def read_items(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    """查询所有商品（支持分页）"""
    return crud.get_items(db, skip=skip, limit=limit)


# ---------- 新增 ----------
@app.post('/items', response_model=schemas.ItemResponse)
def create_item(item: schemas.ItemCreate, db: Session = Depends(get_db)):
    """创建新商品"""
    return crud.create_item(db=db, item=item)


# ---------- 查询单个 ----------
@app.get('/items/{item_id}', response_model=schemas.ItemResponse)
def read_item(item_id: int, db: Session = Depends(get_db)):
    """根据 ID 获取单个商品"""
    db_item = crud.get_item(db, item_id=item_id)
    if db_item is None:
        raise HTTPException(status_code=404, detail='商品不存在')
    return db_item


# ---------- 修改 ----------
@app.put('/items/{item_id}', response_model=schemas.ItemResponse)
def update_item(item_id: int, item: schemas.ItemUpdate, db: Session = Depends(get_db)):
    """更新商品"""
    db_item = crud.update_item(db, item_id=item_id, item=item)
    if db_item is None:
        raise HTTPException(status_code=404, detail='商品不存在')
    return db_item


# ---------- 删除 ----------
@app.delete('/items/{item_id}')
def delete_item(item_id: int, db: Session = Depends(get_db)):
    """删除商品"""
    db_item = crud.delete_item(db, item_id=item_id)
    if db_item is None:
        raise HTTPException(status_code=404, detail='商品不存在')
    return {'message': '删除成功'}


if __name__ == '__main__':
    import uvicorn
    uvicorn.run('main:app', host='127.0.0.1', port=8000, reload=True)
