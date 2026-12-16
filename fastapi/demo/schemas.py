from typing import Optional

from pydantic import BaseModel, ConfigDict


class ItemBase(BaseModel):
    name: str
    price: float


class ItemCreate(ItemBase):
    """新增商品时的请求体"""


class ItemUpdate(BaseModel):
    """修改商品时的请求体：字段都可以不传"""

    name: Optional[str] = None
    price: Optional[float] = None


class ItemOut(ItemBase):
    """返回给前端的商品数据"""

    id: int
    model_config = ConfigDict(from_attributes=True)
