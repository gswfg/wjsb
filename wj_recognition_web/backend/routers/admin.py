import csv
import io
import os

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from sqlalchemy import func
from sqlalchemy.orm import Session

from config import MODE_LABELS, MODEL_DIR, MODEL_FILENAME_MAP, UPLOAD_DIR
from database import get_db, now
from deps import require_admin
from models import CartItem, Correction, Feedback, Log, Order, OrderItem, Product, Record, User
from schemas import CorrectionUpdate, ModeIn, ProductUpdate
from security import hash_password
from services.helpers import paginate, record_to_dict, user_to_dict
from routers.shop import product_to_dict
from services.predictor_service import get_default_mode, get_predictor, set_default_mode

router = APIRouter(prefix='/api/admin', tags=['管理员'])


def _log(db, user, action, detail):
    db.add(Log(user_id=user.id, action=action, detail=detail, created_at=now()))


@router.get('/dashboard')
def dashboard(admin=Depends(require_admin), db: Session = Depends(get_db)):
    users_count = db.query(User).count()
    records_count = db.query(Record).count()
    today = now()[:10]
    today_count = db.query(Record).filter(Record.created_at.like(today + '%')).count()
    feedback_count = db.query(Feedback).filter(Feedback.status == '待处理').count()
    pending_corrections = db.query(Correction).filter(Correction.status == '待确认').count()
    orders_count = db.query(Order).count()
    paid_rows = db.query(Order.total).filter(Order.status == '已支付').all()

    stat_rows = (db.query(Record.predicted, func.count(Record.id))
                 .group_by(Record.predicted).order_by(func.count(Record.id).desc()).all())
    recent_rows = (db.query(Record, User.username)
                   .outerjoin(User, User.id == Record.user_id)
                   .order_by(Record.id.desc()).limit(10).all())
    log_rows = (db.query(Log, User.username).outerjoin(User, User.id == Log.user_id)
                .order_by(Log.id.desc()).limit(8).all())

    return {
        'users_count': users_count,
        'records_count': records_count,
        'today_count': today_count,
        'feedback_count': feedback_count,
        'pending_corrections': pending_corrections,
        'orders_count': orders_count,
        'shop_income': round(sum(t for (t,) in paid_rows), 2),
        'distribution': [{'predicted': name, 'c': count} for name, count in stat_rows],
        'recent': [record_to_dict(rec, username) for rec, username in recent_rows],
        'logs': [{'id': row.id, 'username': username, 'action': row.action,
                  'detail': row.detail, 'created_at': row.created_at}
                 for row, username in log_rows],
    }


@router.get('/users')
def list_users(q: str = '', admin=Depends(require_admin), db: Session = Depends(get_db)):
    query = db.query(User)
    if q.strip():
        query = query.filter(User.username.like('%' + q.strip() + '%'))
    return [user_to_dict(u) for u in query.order_by(User.id).all()]


@router.post('/users/{user_id}/{action}')
def user_action(user_id: int, action: str, admin=Depends(require_admin),
                db: Session = Depends(get_db)):
    target = db.query(User).filter(User.id == user_id).first()
    if target is None:
        raise HTTPException(status_code=404, detail='用户不存在')
    if target.id == admin.id:
        raise HTTPException(status_code=400, detail='不能操作当前登录的管理员账号')

    if action == 'toggle':
        target.is_active = 0 if target.is_active else 1
        state = '启用' if target.is_active else '禁用'
        _log(db, admin, '用户管理', f'{state} 用户 {target.username}')
        message = '已' + state
    elif action == 'reset':
        target.password = hash_password('123456')
        _log(db, admin, '用户管理', f'重置 {target.username} 的密码')
        message = '密码已重置为 123456'
    elif action == 'delete':
        db.query(Record).filter(Record.user_id == user_id).delete()
        db.query(Correction).filter(Correction.user_id == user_id).delete()
        db.query(Feedback).filter(Feedback.user_id == user_id).delete()
        db.query(CartItem).filter(CartItem.user_id == user_id).delete()
        db.query(OrderItem).filter(OrderItem.order_id.in_(
            db.query(Order.id).filter(Order.user_id == user_id))).delete(synchronize_session=False)
        db.query(Order).filter(Order.user_id == user_id).delete()
        db.delete(target)
        _log(db, admin, '用户管理', f'删除用户 {target.username}')
        message = '用户已删除'
    else:
        raise HTTPException(status_code=400, detail='未知操作')

    db.commit()
    return {'ok': True, 'message': message}


@router.get('/records')
def admin_records(page: int = 1, per_page: int = 12, predicted: str = '',
                  admin=Depends(require_admin), db: Session = Depends(get_db)):
    predicted = (predicted or '').strip()
    query = db.query(Record, User.username).outerjoin(User, User.id == Record.user_id)
    if predicted:
        query = query.filter(Record.predicted == predicted)
    total = query.count()
    page, pages = paginate(total, page, per_page)
    rows = (query.order_by(Record.id.desc()).offset((page - 1) * per_page)
            .limit(per_page).all())
    classes = [name for (name,) in db.query(Record.predicted).distinct().all()]
    return {
        'items': [record_to_dict(rec, username) for rec, username in rows],
        'total': total,
        'page': page,
        'pages': pages,
        'classes': classes,
    }


@router.get('/records/export')
def export_records(admin=Depends(require_admin), db: Session = Depends(get_db)):
    rows = (db.query(Record, User.username).outerjoin(User, User.id == Record.user_id)
            .order_by(Record.id.desc()).all())
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(['ID', '用户', '预测模式', '预测结果', '置信度(%)', '时间'])
    for rec, username in rows:
        writer.writerow([rec.id, username, rec.mode, rec.predicted,
                         rec.confidence, rec.created_at])
    content = '\ufeff' + buffer.getvalue()
    return Response(content, media_type='text/csv',
                    headers={'Content-Disposition': 'attachment; filename=records.csv'})




@router.delete('/records/{record_id}')
def delete_record(record_id: int, admin=Depends(require_admin),
                  db: Session = Depends(get_db)):
    """删除一条识别记录（图片没有其他记录引用时一并删除）"""
    record = db.query(Record).filter(Record.id == record_id).first()
    if record is None:
        raise HTTPException(status_code=404, detail='记录不存在')
    image = record.image
    predicted = record.predicted
    db.delete(record)
    _log(db, admin, '识别记录', f'删除记录 #{record_id}（{predicted}）')
    db.commit()
    if image and db.query(Record).filter(Record.image == image).count() == 0:
        try:
            os.remove(os.path.join(UPLOAD_DIR, image))
        except OSError:
            pass
    return {'ok': True, 'message': '记录已删除'}


@router.get('/models')
def admin_models(admin=Depends(require_admin)):
    predictor = get_predictor()
    return {
        'modes': MODE_LABELS,
        'default_mode': get_default_mode(),
        'available_modes': predictor.available_modes(),
        'model_info': predictor.model_info(),
    }


@router.post('/models/upload')
async def upload_model(role: str = Form('cnn'), model_file: UploadFile = File(None),
                       admin=Depends(require_admin)):
    if model_file is None or not (model_file.filename or '').endswith('.pth'):
        raise HTTPException(status_code=400, detail='请选择 .pth 模型文件')
    filename = MODEL_FILENAME_MAP.get(role, 'stationery_classification_model.pth')
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, filename), 'wb') as f:
        f.write(model_file.file.read())
    return {'ok': True, 'message': '模型已上传并生效'}


@router.delete('/models/{role}')
def delete_model(role: str, admin=Depends(require_admin), db: Session = Depends(get_db)):
    """删除某个模型的权重文件；如果它是默认模式，默认模式切回集成"""
    filename = MODEL_FILENAME_MAP.get(role)
    if filename is None:
        raise HTTPException(status_code=400, detail='模型标识不正确')
    path = os.path.join(MODEL_DIR, filename)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail='该模型文件不存在')
    os.remove(path)
    label = MODE_LABELS.get(role, role)
    message = f'模型文件「{label}」已删除'
    if get_default_mode() == role:
        set_default_mode('ensemble')
        message += '，默认模式已切回加权集成'
    _log(db, admin, '模型管理', f'删除模型文件 {filename}')
    db.commit()
    return {'ok': True, 'message': message}


@router.post('/models/default')
def set_default(data: ModeIn, admin=Depends(require_admin)):
    if data.mode not in MODE_LABELS:
        raise HTTPException(status_code=400, detail='模式不合法')
    set_default_mode(data.mode)
    return {'ok': True, 'message': '默认预测模式已更新'}


@router.get('/feedback')
def admin_feedback(admin=Depends(require_admin), db: Session = Depends(get_db)):
    rows = (db.query(Feedback, User.username).outerjoin(User, User.id == Feedback.user_id)
            .order_by(Feedback.id.desc()).all())
    return [{'id': row.id, 'user_id': row.user_id, 'username': username,
             'content': row.content, 'status': row.status, 'created_at': row.created_at}
            for row, username in rows]


@router.post('/feedback/{feedback_id}/done')
def feedback_done(feedback_id: int, admin=Depends(require_admin),
                  db: Session = Depends(get_db)):
    item = db.query(Feedback).filter(Feedback.id == feedback_id).first()
    if item is None:
        raise HTTPException(status_code=404, detail='反馈不存在')
    item.status = '已处理'
    _log(db, admin, '反馈管理', f'处理反馈 #{feedback_id}')
    db.commit()
    return {'ok': True, 'message': '已标记为处理完成'}


# ---------- 纠错记忆 ----------
@router.get('/corrections')
def admin_corrections(admin=Depends(require_admin), db: Session = Depends(get_db)):
    rows = (db.query(Correction, User.username)
            .outerjoin(User, User.id == Correction.user_id)
            .order_by(Correction.id.desc()).all())
    return [{'id': c.id, 'user_id': c.user_id, 'username': username,
             'record_id': c.record_id, 'predicted': c.predicted,
             'correct_class': c.correct_class, 'note': c.note, 'hits': c.hits,
             'status': c.status, 'created_at': c.created_at}
            for c, username in rows]


@router.put('/corrections/{correction_id}')
def update_correction(correction_id: int, data: CorrectionUpdate,
                      admin=Depends(require_admin), db: Session = Depends(get_db)):
    item = db.query(Correction).filter(Correction.id == correction_id).first()
    if item is None:
        raise HTTPException(status_code=404, detail='纠错记忆不存在')
    if data.deleted:
        db.delete(item)
        _log(db, admin, '纠错记忆', f'删除纠错记忆 #{correction_id}')
        db.commit()
        return {'ok': True, 'message': '已删除'}
    if data.correct_class is not None:
        name = data.correct_class.strip()
        if name not in ('订书机', '笔', '本子', '尺子', '橡皮', '杯子'):
            raise HTTPException(status_code=400, detail='类别不合法')
        item.correct_class = name
    if data.status is not None:
        if data.status not in ('待确认', '生效', '已撤销'):
            raise HTTPException(status_code=400, detail='状态不合法')
        item.status = data.status
    _log(db, admin, '纠错记忆', f'修改纠错记忆 #{correction_id}')
    db.commit()
    return {'ok': True, 'message': '已保存'}


@router.delete('/feedback/{feedback_id}')
def delete_feedback(feedback_id: int, admin=Depends(require_admin),
                    db: Session = Depends(get_db)):
    """删除一条反馈"""
    item = db.query(Feedback).filter(Feedback.id == feedback_id).first()
    if item is None:
        raise HTTPException(status_code=404, detail='反馈不存在')
    db.delete(item)
    _log(db, admin, '反馈管理', f'删除反馈 #{feedback_id}')
    db.commit()
    return {'ok': True, 'message': '反馈已删除'}


@router.get('/logs')
def admin_logs(admin=Depends(require_admin), db: Session = Depends(get_db)):
    rows = (db.query(Log, User.username).outerjoin(User, User.id == Log.user_id)
            .order_by(Log.id.desc()).limit(200).all())
    return [{'id': row.id, 'username': username, 'action': row.action,
             'detail': row.detail, 'created_at': row.created_at}
            for row, username in rows]


# ---------- 商城商品 ----------

@router.get('/products')
def admin_products(admin=Depends(require_admin), db: Session = Depends(get_db)):
    rows = db.query(Product).order_by(Product.id).all()
    return [product_to_dict(p, on_sale_only=False) for p in rows]


@router.put('/products/{product_id}')
def update_product(product_id: int, data: ProductUpdate,
                   admin=Depends(require_admin), db: Session = Depends(get_db)):
    """修改商品名称、价格、库存，或上架 / 下架"""
    product = db.query(Product).filter(Product.id == product_id).first()
    if product is None:
        raise HTTPException(status_code=404, detail='商品不存在')
    changes = []
    if data.name is not None:
        name = data.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail='商品名称不能为空')
        if name != product.name:
            changes.append(f'名称改为「{name}」')
            product.name = name[:128]
    if data.price is not None:
        if data.price < 0 or data.price > 99999:
            raise HTTPException(status_code=400, detail='价格需在 0 到 99999 之间')
        if data.price != product.price:
            changes.append(f'价格改为 ¥{data.price:.2f}')
            product.price = round(data.price, 2)
    if data.stock is not None:
        if data.stock < 0 or data.stock > 99999:
            raise HTTPException(status_code=400, detail='库存需在 0 到 99999 之间')
        if data.stock != product.stock:
            changes.append(f'库存改为 {data.stock}')
            product.stock = int(data.stock)
    if data.is_on is not None:
        state = 1 if data.is_on else 0
        if state != product.is_on:
            changes.append('上架' if state else '下架')
            product.is_on = state
    if changes:
        _log(db, admin, '商品管理', f'商品 #{product.id} {product.name}：' + '，'.join(changes))
        db.commit()
    return {'ok': True, 'message': '已保存' if changes else '没有改动',
            'product': product_to_dict(product, on_sale_only=False)}
