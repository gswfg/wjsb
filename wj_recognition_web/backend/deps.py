from fastapi import Depends, HTTPException, Request
from sqlalchemy.orm import Session

from database import get_db
from models import User
from security import REMEMBER_COOKIE, verify_remember_token


def get_current_user(request: Request, db: Session = Depends(get_db)):
    """从 session 或「记住我」Cookie 中取出当前用户，没登录返回 None"""
    user_id = request.session.get('user_id')
    if not user_id:
        user_id = verify_remember_token(request.cookies.get(REMEMBER_COOKIE, ''))
        if user_id:
            request.session['user_id'] = user_id
    if not user_id:
        return None
    return db.query(User).filter(User.id == user_id).first()


def require_user(user=Depends(get_current_user)):
    if user is None:
        raise HTTPException(status_code=401, detail='请先登录')
    return user


def require_admin(user=Depends(get_current_user)):
    if user is None:
        raise HTTPException(status_code=401, detail='请先登录')
    if user.role != 'admin':
        raise HTTPException(status_code=403, detail='需要管理员权限')
    return user
