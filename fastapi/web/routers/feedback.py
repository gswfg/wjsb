from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from database import get_db, now
from deps import require_user
from models import Feedback, Log
from schemas import FeedbackIn

router = APIRouter(prefix='/api/feedback', tags=['意见反馈'])


@router.get('')
def list_feedback(user=Depends(require_user), db: Session = Depends(get_db)):
    rows = (db.query(Feedback).filter(Feedback.user_id == user.id)
            .order_by(Feedback.id.desc()).all())
    return [{'id': row.id, 'content': row.content, 'status': row.status,
             'created_at': row.created_at} for row in rows]


@router.post('')
def create_feedback(data: FeedbackIn, user=Depends(require_user), db: Session = Depends(get_db)):
    content = data.content.strip()
    if len(content) < 2:
        raise HTTPException(status_code=400, detail='反馈内容太短')
    db.add(Feedback(user_id=user.id, content=content, status='待处理', created_at=now()))
    db.add(Log(user_id=user.id, action='反馈', detail=content[:50], created_at=now()))
    db.commit()
    return {'ok': True, 'message': '反馈已提交'}
