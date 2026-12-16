from pydantic import BaseModel


class LoginIn(BaseModel):
    """登录请求"""

    username: str
    password: str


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


class ModeIn(BaseModel):
    """设置默认预测模式"""

    mode: str
