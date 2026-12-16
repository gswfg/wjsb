from pydantic import BaseModel, ConfigDict


class ItemBase(BaseModel):
    """商品基础模型（用于继承）"""

    name: str
    price: float


class ItemCreate(ItemBase):
    """创建商品请求模型"""

    pass


class ItemUpdate(ItemBase):
    """更新商品请求模型"""

    pass


class ItemResponse(ItemBase):
    """查询商品时，后端返回什么"""

    id: int
    model_config = ConfigDict(from_attributes=True)
