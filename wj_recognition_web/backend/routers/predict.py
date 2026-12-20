import base64
import os
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import Image
from sqlalchemy.orm import Session

from config import ALLOWED_EXTS, MODE_LABELS, UPLOAD_DIR
from database import get_db, now
from deps import require_user
from models import Correction, Log, Record
from schemas import CorrectionIn
from services.corrections import submit_correction
from services.image_hash import find_correction
from services.predictor_service import get_default_mode, get_predictor

router = APIRouter(prefix='/api', tags=['识别'])


def save_uploaded_image(file: UploadFile):
    ext = os.path.splitext(file.filename or '')[1].lower()
    if ext not in ALLOWED_EXTS:
        ext = '.jpg'
    filename = uuid.uuid4().hex + ext
    path = os.path.join(UPLOAD_DIR, filename)
    with open(path, 'wb') as f:
        f.write(file.file.read())
    return filename, path


def save_base64_image(data_url: str):
    if ',' in data_url:
        data_url = data_url.split(',', 1)[1]
    raw = base64.b64decode(data_url)
    filename = uuid.uuid4().hex + '.jpg'
    path = os.path.join(UPLOAD_DIR, filename)
    with open(path, 'wb') as f:
        f.write(raw)
    return filename, path


@router.post('/predict/correct')
def correct_prediction(data: CorrectionIn, user=Depends(require_user),
                       db: Session = Depends(get_db)):
    """识别结果就地纠错：写入反馈与操作日志，并记住图片特征供下次识别自动套用"""
    return submit_correction(db, user, data.record_id, data.correct_class, data.note)


@router.get('/models')
def list_models(user=Depends(require_user)):
    predictor = get_predictor()
    return {
        'modes': MODE_LABELS,
        'default_mode': get_default_mode(),
        'available_modes': predictor.available_modes(),
        'model_info': predictor.model_info(),
    }


@router.post('/predict')
async def predict(mode: str = Form(None),
                  image: UploadFile = File(None),
                  image_data: str = Form(None),
                  user=Depends(require_user),
                  db: Session = Depends(get_db)):
    mode = mode or get_default_mode()
    try:
        if image is not None and image.filename:
            filename, path = save_uploaded_image(image)
        elif image_data:
            filename, path = save_base64_image(image_data)
        else:
            raise HTTPException(status_code=400, detail='没有收到图片')

        pil = Image.open(path).convert('RGB')
        predictor = get_predictor()
        result = predictor.predict(pil, mode)
        if result is None:
            raise HTTPException(status_code=500, detail='模型未加载，无法预测')

        class_name = result['class']
        original_class = None
        hit, dist = find_correction(db, pil, Correction)
        if hit is not None:
            original_class = class_name
            class_name = hit.correct_class
            hit.hits = (hit.hits or 0) + 1
            db.commit()

        record = Record(user_id=user.id, mode=result['mode'], predicted=class_name,
                        confidence=result['confidence'], image=filename, created_at=now())
        db.add(record)
        db.commit()
        db.refresh(record)

        log_detail = f"{MODE_LABELS.get(result['mode'], result['mode'])} 预测为 {class_name}"
        if original_class:
            log_detail += f'（纠错记忆 #{hit.id} 修正，原为 {original_class}）'
        db.add(Log(user_id=user.id, action='预测', detail=log_detail, created_at=now()))
        db.commit()

        return {
            'ok': True,
            'id': record.id,
            'class': class_name,
            'confidence': result['confidence'],
            'mode': result['mode'],
            'mode_label': MODE_LABELS.get(result['mode'], result['mode']),
            'probs': result['probs'],
            'image_url': '/uploads/' + filename,
            'corrected': original_class is not None,
            'original_class': original_class,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'预测失败：{e}')
