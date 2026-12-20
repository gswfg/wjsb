import base64
import os
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import Image
from sqlalchemy.orm import Session

from config import ALLOWED_EXTS, MODE_LABELS, UPLOAD_DIR
from database import get_db, now
from deps import require_user
from models import Correction, Feedback, Log, Record
from schemas import CorrectionIn
from services.image_hash import dhash, find_correction, hash_to_hex
from services.predictor_service import get_default_mode, get_predictor

router = APIRouter(prefix='/api/chat', tags=['聊天助手'])

STATIONERY_CLASSES = ['订书机', '笔', '本子', '尺子', '橡皮', '杯子']
NON_STATIONERY = {'杯子'}
UNREADABLE_MSG = '无法识别，请上传清晰、主体明确的图片。'
QA_IRRELEVANT_MSG = '仅回答与本项目及六类物品相关的问题。'
RECOGNIZE_MIN_CONF = 35.0


def _answer_text(text):
    """纯文字问答：回答六类文具或本项目相关问题，其余固定回复"""
    q = (text or '').strip()
    if not q:
        return {'type': 'qa', 'related': False, 'answer': '', 'message': QA_IRRELEVANT_MSG}

    for name in sorted(STATIONERY_CLASSES, key=len, reverse=True):
        if name in q:
            yes = name not in NON_STATIONERY
            if '是' in q and '吗' in q:
                answer = f'{"是" if yes else "不是"}。{name}属于{"文具" if yes else "非文具（干扰项）"}。'
            else:
                answer = f'{name}：{"文具" if yes else "非文具（干扰项，不属于文具）"}。'
            return {'type': 'qa', 'related': True, 'answer': answer, 'message': ''}

    if any(k in q for k in ('模型', '准确率', '准确')):
        return {
            'type': 'qa', 'related': True, 'message': '',
            'answer': ('本系统提供 9 个单模型模式：四层 CNN（教师/学生）、ResNet18（教师/学生）、'
                       'AlexNet（教师/学生）、ResNet50（微调/从零）、ResNet101（微调），'
                       '以及加权集成模式（测试集 93.09%）。'),
        }
    if any(k in q for k in ('类别', '哪些')):
        return {
            'type': 'qa', 'related': True, 'message': '',
            'answer': '可以识别 6 类：订书机、笔、本子、尺子、橡皮，以及非文具干扰项杯子。',
        }
    project_kw = ('文具', '项目', '识别', '助手', '上传', '图片', '怎么用', '功能',
                  '历史', '反馈', '个人中心', '分类')
    if any(k in q for k in project_kw):
        return {
            'type': 'qa', 'related': True, 'message': '',
            'answer': ('我是文具识别聊天助手：可以上传图片识别 6 类文具，也可以输入文字提问。'
                       '识别记录在“历史”里查看，个人中心可修改密码，意见反馈可提交问题。'),
        }
    return {'type': 'qa', 'related': False, 'answer': '', 'message': QA_IRRELEVANT_MSG}


def _save_uploaded_image(file):
    ext = os.path.splitext(file.filename or '')[1].lower()
    if ext not in ALLOWED_EXTS:
        ext = '.jpg'
    filename = uuid.uuid4().hex + ext
    path = os.path.join(UPLOAD_DIR, filename)
    with open(path, 'wb') as f:
        f.write(file.file.read())
    return filename, path


def _save_base64_image(data_url):
    if ',' in data_url:
        data_url = data_url.split(',', 1)[1]
    raw = base64.b64decode(data_url)
    filename = uuid.uuid4().hex + '.jpg'
    path = os.path.join(UPLOAD_DIR, filename)
    with open(path, 'wb') as f:
        f.write(raw)
    return filename, path


@router.post('/correct')
def correct_recognition(data: CorrectionIn, user=Depends(require_user),
                        db: Session = Depends(get_db)):
    """就地纠错：登记正确类别，写入反馈与日志，并记住这张图的特征供下次识别自动套用"""
    correct_class = (data.correct_class or '').strip()
    if correct_class not in STATIONERY_CLASSES:
        raise HTTPException(status_code=400, detail='请选择有效的类别')
    record = (db.query(Record)
              .filter(Record.id == data.record_id, Record.user_id == user.id)
              .first())
    if not record:
        raise HTTPException(status_code=404, detail='识别记录不存在')

    note = (data.note or '').strip()[:200]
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


@router.post('')
async def chat(message: str = Form(''), image: UploadFile = File(None),
               image_data: str = Form(None), mode: str = Form(None),
               user=Depends(require_user), db: Session = Depends(get_db)):
    """聊天助手：有图片就识别，没有图片就回答文字问题"""
    text = (message or '').strip()
    try:
        filename = ''
        path = ''
        if image is not None and image.filename:
            filename, path = _save_uploaded_image(image)
        elif image_data:
            filename, path = _save_base64_image(image_data)
        elif text:
            result = _answer_text(text)
            result['ok'] = True
            return result
        else:
            raise HTTPException(status_code=400, detail='请输入文字或选择图片')

        pil = Image.open(path).convert('RGB')
        predictor = get_predictor()
        result = predictor.predict(pil, mode or get_default_mode())
        if result is None:
            raise HTTPException(status_code=500, detail='模型未加载，无法预测')

        class_name = result['class']
        confidence = result['confidence']
        mode_used = result['mode']
        classes = [{'name': p['name'], 'prob': p['value']} for p in result['probs']]

        # 命中纠错记忆：这张图（或相似图）曾被用户纠正，直接套用正确类别
        correction = None
        original_class = None
        corrected_by = None
        hit, dist = find_correction(db, pil, Correction)
        if hit is not None:
            original_class = class_name
            class_name = hit.correct_class
            corrected_by = hit.id
            hit.hits = (hit.hits or 0) + 1
            db.commit()

        if confidence < RECOGNIZE_MIN_CONF and hit is None:
            return {
                'ok': True, 'type': 'recognition', 'status': 'unreadable',
                'items': [], 'message': UNREADABLE_MSG, 'confidence': confidence,
                'classes': classes, 'mode': mode_used,
                'mode_label': MODE_LABELS.get(mode_used, mode_used),
            }

        is_stationery = class_name not in NON_STATIONERY
        note = ('属于文具' if is_stationery else '干扰项，不属于文具')
        if corrected_by:
            note += f'（根据纠错记忆修正，原识别为「{original_class}」）'
        item = {
            'name': class_name, 'is_stationery': is_stationery, 'note': note,
        }
        record = Record(user_id=user.id, mode=mode_used, predicted=class_name,
                        confidence=confidence, image=filename, created_at=now())
        db.add(record)
        db.commit()
        db.refresh(record)

        log_detail = f'{MODE_LABELS.get(mode_used, mode_used)} 识别为 {class_name}'
        if corrected_by:
            log_detail += f'（纠错记忆 #{corrected_by} 修正，原为 {original_class}）'
        db.add(Log(user_id=user.id, action='聊天识别', detail=log_detail, created_at=now()))
        db.commit()

        return {
            'ok': True, 'type': 'recognition', 'status': 'ok', 'items': [item],
            'message': '', 'confidence': confidence, 'classes': classes,
            'mode': mode_used, 'mode_label': MODE_LABELS.get(mode_used, mode_used),
            'image_url': '/uploads/' + filename, 'record_id': record.id,
            'corrected': bool(corrected_by), 'original_class': original_class,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'聊天识别失败：{e}')
