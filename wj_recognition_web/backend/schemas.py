from pydantic import BaseModel


class LoginIn(BaseModel):
    """登录请求"""

    username: str
    password: str
    remember: bool = False


class RegisterIn(BaseModel):
    """注册请求"""

    username: str
    password: str
    confirm: str


class PasswordIn(BaseModel):
    """修改密码请求"""

    old_password: str
    new_password: str
    confirm: str


class FeedbackIn(BaseModel):
    """提交反馈请求"""

    content: str


class CorrectionIn(BaseModel):
    """聊天识别结果的纠错请求"""

    record_id: int
    correct_class: str
    note: str = ''


class CorrectionUpdate(BaseModel):
    """管理员修改纠错记忆：可改正确类别、状态，或删除"""

    correct_class: str | None = None
    status: str | None = None
    deleted: bool = False


class ModeIn(BaseModel):
    """设置默认预测模式"""

    mode: str


class CartIn(BaseModel):
    """加入购物车"""

    product_id: int
    quantity: int = 1


class CartUpdate(BaseModel):
    """修改购物车数量"""

    quantity: int


class OrderIn(BaseModel):
    """提交订单（收货备注可选，仅用于演示）"""

    address: str = ''


class ProductUpdate(BaseModel):
    """管理员修改商品"""

    name: str | None = None
    price: float | None = None
    stock: int | None = None
    is_on: int | None = None
