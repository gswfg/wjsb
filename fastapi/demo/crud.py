from sqlalchemy.orm import Session

from models import Item
from schemas import ItemCreate, ItemUpdate


def get_items(db: Session):
    """查询所有商品"""
    return db.query(Item).order_by(Item.id).all()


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
    """修改商品，只改传进来的字段"""
    obj = get_item(db, item_id)
    if obj is None:
        return None
    if item.name is not None:
        obj.name = item.name
    if item.price is not None:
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
