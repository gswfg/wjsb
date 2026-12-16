from sqlalchemy.orm import Session

from models import Item
from schemas import ItemCreate, ItemUpdate


def get_items(db: Session, skip: int = 0, limit: int = 100):
    """
    查询所有商品（支持分页）

    参数:
        db: 数据库会话
        skip: 跳过的记录数（用于分页）
        limit: 返回的最大记录数

    返回:
        商品列表
    """
    return db.query(Item).offset(skip).limit(limit).all()


def get_item(db: Session, item_id: int):
    """按 id 查询单个商品，不存在返回 None"""
    return db.query(Item).filter(Item.id == item_id).first()


def create_item(db: Session, item: ItemCreate):
    """新增商品"""
    obj = Item(name=item.name, price=item.price)
    db.add(obj)
    db.commit()
    db.refresh(obj)
    return obj


def update_item(db: Session, item_id: int, item: ItemUpdate):
    """修改商品（name、price 都要传）"""
    obj = get_item(db, item_id)
    if obj is None:
        return None
    obj.name = item.name
    obj.price = item.price
    db.commit()
    db.refresh(obj)
    return obj


def delete_item(db: Session, item_id: int):
    """删除商品，返回被删除的记录；不存在返回 None"""
    obj = get_item(db, item_id)
    if obj is None:
        return None
    db.delete(obj)
    db.commit()
    return obj
