from database import Base, SessionLocal, engine, now
from models import User
from security import hash_password


def seed():
    """建表，并确保管理员账号存在（admin / admin123）"""
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        if db.query(User).filter(User.username == 'admin').first() is None:
            db.add(User(username='admin', password=hash_password('admin123'),
                        role='admin', is_active=1, created_at=now()))
            db.commit()
    finally:
        db.close()
