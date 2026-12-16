from sqlalchemy.orm import Session

from models import Product
from schemas import ProductCreate, ProductUpdate


def get_products(db: Session):
    """查询所有商品"""
    return db.query(Product).order_by(Product.id).all()


def get_product(db: Session, product_id: int):
    """按 id 查询单个商品，不存在返回 None"""
    return db.query(Product).filter(Product.id == product_id).first()


def create_product(db: Session, product: ProductCreate):
    """新增商品"""
    item = Product(name=product.name, price=product.price)
    db.add(item)
    db.commit()
    db.refresh(item)
    return item


def update_product(db: Session, product_id: int, product: ProductUpdate):
    """修改商品，只改传进来的字段"""
    item = get_product(db, product_id)
    if item is None:
        return None
    if product.name is not None:
        item.name = product.name
    if product.price is not None:
        item.price = product.price
    db.commit()
    db.refresh(item)
    return item


def delete_product(db: Session, product_id: int):
    """删除商品，返回被删除的记录；不存在返回 None"""
    item = get_product(db, product_id)
    if item is None:
        return None
    db.delete(item)
    db.commit()
    return item
