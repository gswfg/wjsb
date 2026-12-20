"""识别结果纠错：校验、写入反馈与操作日志，并记住图片感知哈希供下次自动纠错。"""

import os

from fastapi import HTTPException
from PIL import Image

from config import UPLOAD_DIR
from database import now
from models import Correction, Feedback, Log, Record
from services.image_hash import dhash, hash_to_hex

STATIONERY_CLASSES = ['订书机', '笔', '本子', '尺子', '橡皮', '杯子']


def submit_correction(db, user, record_id, correct_class, note=''):
    """提交一条识别纠错，返回给前端的提示信息。

    - 校验类别与识别记录归属
    - 写入反馈表（管理端“反馈管理”可查看）
    - 写入操作日志
    - 记录图片感知哈希，状态“待确认”，管理员确认后下次识别自动套用正确类别
    """
    correct_class = (correct_class or '').strip()
    if correct_class not in STATIONERY_CLASSES:
        raise HTTPException(status_code=400, detail='请选择有效的类别')
    record = (db.query(Record)
              .filter(Record.id == record_id, Record.user_id == user.id)
              .first())
    if not record:
        raise HTTPException(status_code=404, detail='识别记录不存在')

    note = (note or '').strip()[:200]
    detail = (f'识别纠错：记录 #{record.id}「{record.predicted}」'
              f'→「{correct_class}」' + (f'，备注：{note}' if note else ''))

    # 记住这张图的感知哈希；同一张图（或轻微压缩/缩放）下次识别会自动套用正确类别
    remembered = False
    image_path = os.path.join(UPLOAD_DIR, os.path.basename(record.image or ''))
    if os.path.isfile(image_path):
        try:
            img_hash = hash_to_hex(dhash(Image.open(image_path).convert('RGB')))
            existing = (db.query(Correction)
                        .filter(Correction.img_hash == img_hash,
                                Correction.user_id == user.id).first())
            if existing:
                existing.correct_class = correct_class
                existing.predicted = record.predicted
                existing.note = note
                existing.status = '待确认'
            else:
                db.add(Correction(user_id=user.id, record_id=record.id, img_hash=img_hash,
                                  predicted=record.predicted, correct_class=correct_class,
                                  note=note, hits=0, status='待确认', created_at=now()))
            remembered = True
        except Exception:
            remembered = False

    db.add(Feedback(user_id=user.id, content=detail, status='待处理', created_at=now()))
    db.add(Log(user_id=user.id, action='纠错', detail=detail[:80], created_at=now()))
    db.commit()
    return {
        'ok': True, 'message': '纠错已提交，待管理员确认后生效',
        'correct_class': correct_class, 'remembered': remembered,
    }
