from sqlalchemy import Column, Float, Integer, String, Text, UniqueConstraint

from database import Base


class User(Base):
    """用户表：管理员 / 普通用户"""

    __tablename__ = 'users'

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    username = Column(String(64), unique=True, nullable=False)
    password = Column(String(255), nullable=False)
    role = Column(String(16), nullable=False, default='user')
    is_active = Column(Integer, nullable=False, default=1)
    created_at = Column(String(32), nullable=False)


class Record(Base):
    """识别记录表"""

    __tablename__ = 'records'

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(Integer, nullable=False, index=True)
    mode = Column(String(32), nullable=False)
    predicted = Column(String(64), nullable=False)
    confidence = Column(Float, nullable=False)
    image = Column(String(255), nullable=False)
    created_at = Column(String(32), nullable=False)


class Correction(Base):
    """纠错记忆表：记住被纠正图片的感知哈希，再次识别同一张图时自动套用正确类别"""

    __tablename__ = 'corrections'

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(Integer, nullable=False, index=True)
    record_id = Column(Integer, nullable=False)
    img_hash = Column(String(32), nullable=False, index=True)
    predicted = Column(String(64), nullable=False)
    correct_class = Column(String(64), nullable=False)
    note = Column(Text)
    hits = Column(Integer, nullable=False, default=0)
    status = Column(String(16), nullable=False, default='生效')
    created_at = Column(String(32), nullable=False)


class Feedback(Base):
    """意见反馈表"""

    __tablename__ = 'feedback'

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    status = Column(String(16), nullable=False, default='待处理')
    created_at = Column(String(32), nullable=False)


class Log(Base):
    """操作日志表"""

    __tablename__ = 'logs'

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(Integer, nullable=True)
    action = Column(String(64), nullable=False)
    detail = Column(Text)
    created_at = Column(String(32), nullable=False)


class Product(Base):
    """商城商品表：按文具类别归类，下架后商城不再展示"""

    __tablename__ = 'products'

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    name = Column(String(128), nullable=False)
    category = Column(String(32), nullable=False, index=True)
    price = Column(Float, nullable=False)
    stock = Column(Integer, nullable=False, default=0)
    sales = Column(Integer, nullable=False, default=0)
    image = Column(String(255), nullable=False, default='')
    description = Column(Text)
    is_on = Column(Integer, nullable=False, default=1)
    created_at = Column(String(32), nullable=False)


class CartItem(Base):
    """购物车表：每个用户每种商品一行"""

    __tablename__ = 'cart_items'
    __table_args__ = (UniqueConstraint('user_id', 'product_id', name='uq_cart_user_product'),)

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(Integer, nullable=False, index=True)
    product_id = Column(Integer, nullable=False)
    quantity = Column(Integer, nullable=False, default=1)
    created_at = Column(String(32), nullable=False)


class Order(Base):
    """商城订单表：status 为 待付款 / 已支付 / 已取消"""

    __tablename__ = 'orders'

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(Integer, nullable=False, index=True)
    total = Column(Float, nullable=False)
    status = Column(String(16), nullable=False, default='待付款')
    address = Column(Text)
    created_at = Column(String(32), nullable=False)


class OrderItem(Base):
    """订单明细表：下单时的商品名、单价和数量快照"""

    __tablename__ = 'order_items'

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    order_id = Column(Integer, nullable=False, index=True)
    product_id = Column(Integer, nullable=False)
    name = Column(String(128), nullable=False)
    price = Column(Float, nullable=False)
    quantity = Column(Integer, nullable=False)
    image = Column(String(255), nullable=False, default='')
