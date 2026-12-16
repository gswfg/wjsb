from sqlalchemy import Column, Float, Integer, String, Text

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
