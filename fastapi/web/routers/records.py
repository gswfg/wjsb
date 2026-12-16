from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from database import get_db
from deps import require_user
from models import Record
from services.helpers import paginate, record_to_dict

router = APIRouter(prefix='/api/records', tags=['识别记录'])


@router.get('')
def list_records(page: int = 1, per_page: int = 8,
                 user=Depends(require_user), db: Session = Depends(get_db)):
    total = db.query(Record).filter(Record.user_id == user.id).count()
    page, pages = paginate(total, page, per_page)
    rows = (db.query(Record).filter(Record.user_id == user.id)
            .order_by(Record.id.desc()).offset((page - 1) * per_page)
            .limit(per_page).all())
    stat_rows = (db.query(Record.predicted, func.count(Record.id))
                 .filter(Record.user_id == user.id).group_by(Record.predicted)
                 .order_by(func.count(Record.id).desc()).all())
    return {
        'items': [record_to_dict(r) for r in rows],
        'total': total,
        'page': page,
        'pages': pages,
        'stats': [{'predicted': name, 'c': count} for name, count in stat_rows],
    }


@router.delete('/{record_id}')
def delete_record(record_id: int, user=Depends(require_user), db: Session = Depends(get_db)):
    record = (db.query(Record)
              .filter(Record.id == record_id, Record.user_id == user.id).first())
    if record is None:
        raise HTTPException(status_code=404, detail='记录不存在')
    db.delete(record)
    db.commit()
    return {'ok': True, 'message': '记录已删除'}
