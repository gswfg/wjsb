from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy import func
from sqlalchemy.orm import Session

from database import get_db, now
from deps import get_current_user
from models import Log, User
from schemas import LoginIn, RegisterIn
from security import (REMEMBER_COOKIE, REMEMBER_MAX_AGE, hash_password,
                      make_remember_token, verify_password)

router = APIRouter(prefix='/api/auth', tags=['认证'])


@router.post('/login')
def login(data: LoginIn, request: Request, response: Response,
          db: Session = Depends(get_db)):
    username = data.username.strip().lower()
    user = db.query(User).filter(func.lower(User.username) == username).first()
    if user is None or not verify_password(user.password, data.password):
        raise HTTPException(status_code=401, detail='用户名或密码错误')
    if not user.is_active:
        raise HTTPException(status_code=403, detail='该账号已被禁用，请联系管理员')

    request.session['user_id'] = user.id
    if data.remember:
        response.set_cookie(REMEMBER_COOKIE, make_remember_token(user.id),
                            max_age=REMEMBER_MAX_AGE, httponly=True, samesite='lax')
    else:
        response.delete_cookie(REMEMBER_COOKIE)
    db.add(Log(user_id=user.id, action='登录', detail=f'用户 {user.username} 登录成功',
               created_at=now()))
    db.commit()
    return {'ok': True, 'user': {'id': user.id, 'username': user.username, 'role': user.role}}


@router.post('/register')
def register(data: RegisterIn, db: Session = Depends(get_db)):
    username = data.username.strip().lower()
    if len(username) < 3:
        raise HTTPException(status_code=400, detail='用户名至少 3 个字符')
    if len(data.password) < 4:
        raise HTTPException(status_code=400, detail='密码至少 4 个字符')
    if data.password != data.confirm:
        raise HTTPException(status_code=400, detail='两次输入的密码不一致')
    if db.query(User).filter(func.lower(User.username) == username).first():
        raise HTTPException(status_code=400, detail='用户名已存在')

    db.add(User(username=username, password=hash_password(data.password),
                role='user', is_active=1, created_at=now()))
    db.commit()
    return {'ok': True, 'message': '注册成功，请登录'}


@router.post('/logout')
def logout(request: Request, response: Response, user=Depends(get_current_user),
           db: Session = Depends(get_db)):
    if user is not None:
        db.add(Log(user_id=user.id, action='退出', detail=f'用户 {user.username} 退出登录',
                   created_at=now()))
        db.commit()
    request.session.clear()
    response.delete_cookie(REMEMBER_COOKIE)
    return {'ok': True}


@router.get('/me')
def me(user=Depends(get_current_user)):
    if user is None:
        raise HTTPException(status_code=401, detail='未登录')
    return {'id': user.id, 'username': user.username, 'role': user.role,
            'created_at': user.created_at}
