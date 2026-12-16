from sqlalchemy import Column, Float, Integer, String

from database import Base


class Product(Base):
    """商品表：与 fastapi_db.products 对应"""

    __tablename__ = 'products'

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    price = Column(Float, nullable=False)
