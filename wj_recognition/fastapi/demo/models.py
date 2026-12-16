from sqlalchemy import Column, Float, Integer, String

from database import Base


class Item(Base):
    """商品数据表模型"""

    # 表名
    __tablename__ = "items"

    # 字段定义
    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    price = Column(Float, nullable=False)
