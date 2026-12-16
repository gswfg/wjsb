from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from database import get_db, now
from deps import require_user
from models import Log, Record, User
from schemas import PasswordIn
from security import hash_password, verify_password

router = APIRouter(prefix='/api/profile', tags=['个人中心'])


@router.get('')
def get_profile(user=Depends(require_user), db: Session = Depends(get_db)):
    total = db.query(Record).filter(Record.user_id == user.id).count()
    stat_rows = (db.query(Record.predicted, func.count(Record.id))
                 .filter(Record.user_id == user.id).group_by(Record.predicted)
                 .order_by(func.count(Record.id).desc()).all())
    return {
        'user': {'id': user.id, 'username': user.username, 'role': user.role,
                 'created_at': user.created_at},
        'total': total,
        'stats': [{'predicted': name, 'c': count} for name, count in stat_rows],
    }


@router.post('/password')
def change_password(data: PasswordIn, user=Depends(require_user), db: Session = Depends(get_db)):
    if not verify_password(user.password, data.old_password):
        raise HTTPException(status_code=400, detail='原密码错误')
    if len(data.new_password) < 4:
        raise HTTPException(status_code=400, detail='新密码至少 4 个字符')
    if data.new_password != data.confirm:
        raise HTTPException(status_code=400, detail='两次输入的新密码不一致')

    db.query(User).filter(User.id == user.id).update(
        {User.password: hash_password(data.new_password)})
    db.add(Log(user_id=user.id, action='修改密码', detail='用户修改了自己的密码',
               created_at=now()))
    db.commit()
    return {'ok': True, 'message': '密码修改成功'}
