import base64
import csv
import io
import os
import sys
import uuid

from fastapi import FastAPI, Request, File, Form, UploadFile, HTTPException
from fastapi.responses import (HTMLResponse, RedirectResponse, Response,
                               FileResponse, JSONResponse)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware
from jinja2 import pass_context
from werkzeug.security import check_password_hash, generate_password_hash
from PIL import Image

# ---------- 路径与复用 Flask 版的数据层 ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))          # fastapi/web
PROJECT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))       # 项目根目录
WEB_DIR = os.path.join(PROJECT_DIR, 'stationery_recognition_web')
OLD_BACKEND = os.path.join(WEB_DIR, 'backend')
sys.path.insert(0, OLD_BACKEND)
sys.path.insert(0, BASE_DIR)

import mysql_db as db          # noqa: E402  MySQL 数据层
from predictor import Predictor  # noqa: E402  复用模型预测

MODEL_DIR = os.path.join(PROJECT_DIR, 'models')
UPLOAD_DIR = os.path.join(OLD_BACKEND, 'data', 'uploads')
DEFAULT_MODE_FILE = os.path.join(OLD_BACKEND, 'data', 'default_mode.txt')
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title='文具图像识别 - FastAPI 版')
app.add_middleware(SessionMiddleware, secret_key='stationery-web-secret-2026', same_site='lax')

STATIC_DIR = os.path.join(WEB_DIR, 'frontend', 'static')
app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')

templates = Jinja2Templates(directory=os.path.join(BASE_DIR, 'templates'))

predictor = Predictor(MODEL_DIR)
db.init_db()

ALLOWED_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}
MODE_LABELS = {
    'cnn': '四层 CNN（教师）',
    'student': '四层 CNN（学生）',
    'resnet': 'ResNet18（教师）',
    'resnet_student': 'ResNet18（学生）',
    'alexnet': 'AlexNet（教师）',
    'alexnet_student': 'AlexNet（学生）',
    'resnet50': 'ResNet50（微调）',
    'resnet50_scratch': 'ResNet50（从零）',
    'ensemble': '八模型集成',
}


# ==================== 工具 ====================
def current_user(request: Request):
    user_id = request.session.get('user_id')
    if not user_id:
        return None
    return db.query_one('SELECT * FROM users WHERE id = %s', (user_id,))


def flash(request: Request, message: str, category: str = 'message'):
    flashes = request.session.setdefault('_flashes', [])
    flashes.append([category, message])
    request.session['_flashes'] = flashes


@pass_context
def get_flashed_messages(ctx, with_categories=False):
    request = ctx.get('request')
    if request is None:
        return []
    flashes = request.session.pop('_flashes', [])
    if with_categories:
        return [(c, m) for c, m in flashes]
    return [m for _, m in flashes]


templates.env.globals['get_flashed_messages'] = get_flashed_messages

from urllib.parse import urlencode


@pass_context
def flask_like_url_for(ctx, name, **params):
    """兼容 Flask 写法的 url_for：路径参数进路径，其余进查询串"""
    request = ctx.get('request')
    if request is None:
        return '#'
    try:
        if name == 'static':
            return str(request.url_for('static', path=params.get('path', '')))

        path_params = {}
        query = {}
        for route in request.app.routes:
            if getattr(route, 'name', None) == name:
                convertors = getattr(route, 'param_convertors', {}) or {}
                for key, value in params.items():
                    if key in convertors:
                        path_params[key] = value
                    else:
                        query[key] = value
                break
        else:
            query = dict(params)

        url = str(request.url_for(name, **path_params))
        if query:
            url += '?' + urlencode(query)
        return url
    except Exception:
        return '#'


templates.env.globals['url_for'] = flask_like_url_for


def login_redirect(request: Request):
    flash(request, '请先登录', 'warning')
    return RedirectResponse('/login?next=' + request.url.path, status_code=303)


def get_default_mode():
    if os.path.isfile(DEFAULT_MODE_FILE):
        with open(DEFAULT_MODE_FILE, 'r', encoding='utf-8') as f:
            mode = f.read().strip()
        if mode in MODE_LABELS:
            return mode
    return 'ensemble'


def set_default_mode(mode):
    os.makedirs(os.path.dirname(DEFAULT_MODE_FILE), exist_ok=True)
    with open(DEFAULT_MODE_FILE, 'w', encoding='utf-8') as f:
        f.write(mode)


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


def paginate(total, page, per_page):
    pages = max(1, (total + per_page - 1) // per_page)
    page = min(max(1, page), pages)
    return page, pages, (page - 1) * per_page


# ==================== 用户端 ====================
@app.get('/', response_class=HTMLResponse)
def index(request: Request):
    user = current_user(request)
    if user is None:
        return login_redirect(request)
    recent = db.query('SELECT * FROM records WHERE user_id = %s ORDER BY id DESC LIMIT 6',
                      (user['id'],))
    return templates.TemplateResponse(request, 'index.html', {
        'user': user, 'recent': recent, 'modes': MODE_LABELS,
        'default_mode': get_default_mode(), 'model_info': predictor.model_info(),
    })


@app.get('/login', response_class=HTMLResponse)
def login(request: Request):
    return templates.TemplateResponse(request, 'login.html', {})


@app.post('/login')
async def login_post(request: Request):
    form = await request.form()
    username = str(form.get('username', '')).strip().lower()
    password = str(form.get('password', ''))

    user = db.query_one('SELECT * FROM users WHERE lower(username) = %s', (username,))
    if user is None or not check_password_hash(user['password'], password):
        flash(request, '用户名或密码错误', 'error')
    elif not user['is_active']:
        flash(request, '该账号已被禁用，请联系管理员', 'error')
    else:
        request.session['user_id'] = user['id']
        db.log_action(user['id'], '登录', f'用户 {user["username"]} 登录成功')
        flash(request, '登录成功', 'success')
        next_url = request.query_params.get('next') or ('/admin' if user['role'] == 'admin' else '/')
        return RedirectResponse(next_url, status_code=303)
    return RedirectResponse('/login', status_code=303)


@app.get('/register', response_class=HTMLResponse)
def register(request: Request):
    return templates.TemplateResponse(request, 'register.html', {})


@app.post('/register')
async def register_post(request: Request):
    form = await request.form()
    username = str(form.get('username', '')).strip().lower()
    password = str(form.get('password', ''))
    confirm = str(form.get('confirm', ''))

    if len(username) < 3:
        flash(request, '用户名至少 3 个字符', 'error')
    elif len(password) < 4:
        flash(request, '密码至少 4 个字符', 'error')
    elif password != confirm:
        flash(request, '两次输入的密码不一致', 'error')
    elif db.query_one('SELECT id FROM users WHERE lower(username) = %s', (username,)):
        flash(request, '用户名已存在', 'error')
    else:
        db.execute(
            'INSERT INTO users (username, password, role, is_active, created_at) VALUES (%s, %s, %s, %s, %s)',
            (username, generate_password_hash(password), 'user', 1, db.now()))
        flash(request, '注册成功，请登录', 'success')
        return RedirectResponse('/login', status_code=303)
    return RedirectResponse('/register', status_code=303)


@app.get('/logout')
def logout(request: Request):
    user = current_user(request)
    if user:
        db.log_action(user['id'], '退出', f'用户 {user["username"]} 退出登录')
    request.session.clear()
    flash(request, '已退出登录', 'success')
    return RedirectResponse('/login', status_code=303)


@app.post('/api/predict')
async def api_predict(request: Request, mode: str = Form(None),
                      image: UploadFile = File(None), image_data: str = Form(None)):
    user = current_user(request)
    if user is None:
        return JSONResponse({'ok': False, 'error': '请先登录'}, status_code=401)

    mode = mode or get_default_mode()
    try:
        if image is not None and image.filename:
            filename, path = save_uploaded_image(image)
        elif image_data:
            filename, path = save_base64_image(image_data)
        else:
            return JSONResponse({'ok': False, 'error': '没有收到图片'}, status_code=400)

        pil = Image.open(path).convert('RGB')
        result = predictor.predict(pil, mode)
        if result is None:
            return JSONResponse({'ok': False, 'error': '模型未加载，无法预测'}, status_code=500)

        db.execute(
            'INSERT INTO records (user_id, mode, predicted, confidence, image, created_at) '
            'VALUES (%s, %s, %s, %s, %s, %s)',
            (user['id'], result['mode'], result['class'], result['confidence'], filename, db.now()))
        db.log_action(user['id'], '预测',
                      f'{MODE_LABELS.get(result["mode"], result["mode"])} 预测为 {result["class"]}')

        return JSONResponse({
            'ok': True, 'class': result['class'], 'confidence': result['confidence'],
            'mode': result['mode'], 'mode_label': MODE_LABELS.get(result['mode'], result['mode']),
            'probs': result['probs'], 'image_url': '/uploads/' + filename,
        })
    except Exception as e:
        return JSONResponse({'ok': False, 'error': f'预测失败：{e}'}, status_code=500)


@app.get('/uploads/{filename}')
def uploaded_file(filename: str):
    path = os.path.join(UPLOAD_DIR, os.path.basename(filename))
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail='文件不存在')
    return FileResponse(path)


@app.get('/history', response_class=HTMLResponse)
def history(request: Request, page: int = 1):
    user = current_user(request)
    if user is None:
        return login_redirect(request)

    total = db.count_records(user_id=user['id'])
    page, pages, offset = paginate(total, page, 8)
    records = db.query(
        'SELECT * FROM records WHERE user_id = %s ORDER BY id DESC LIMIT 8 OFFSET %s',
        (user['id'], offset))
    stats = db.class_distribution(user_id=user['id'])
    return templates.TemplateResponse(request, 'history.html', {
        'user': user, 'records': records, 'page': page, 'pages': pages,
        'total': total, 'stats': stats, 'mode_labels': MODE_LABELS,
    })


@app.post('/history/{record_id}/delete')
def delete_record(request: Request, record_id: int):
    user = current_user(request)
    if user is None:
        return login_redirect(request)
    record = db.query_one('SELECT * FROM records WHERE id = %s AND user_id = %s',
                          (record_id, user['id']))
    if record:
        db.execute('DELETE FROM records WHERE id = %s', (record_id,))
        flash(request, '记录已删除', 'success')
    else:
        flash(request, '记录不存在', 'error')
    return RedirectResponse('/history', status_code=303)


@app.get('/profile', response_class=HTMLResponse)
def profile(request: Request):
    user = current_user(request)
    if user is None:
        return login_redirect(request)
    total = db.count_records(user_id=user['id'])
    stats = db.class_distribution(user_id=user['id'])
    feedbacks = db.query('SELECT * FROM feedback WHERE user_id = %s ORDER BY id DESC', (user['id'],))
    return templates.TemplateResponse(request, 'profile.html', {
        'user': user, 'total': total, 'stats': stats, 'feedbacks': feedbacks,
    })


@app.post('/profile')
async def profile_post(request: Request):
    user = current_user(request)
    if user is None:
        return login_redirect(request)
    form = await request.form()
    old_password = str(form.get('old_password', ''))
    new_password = str(form.get('new_password', ''))
    confirm = str(form.get('confirm', ''))

    if not check_password_hash(user['password'], old_password):
        flash(request, '原密码错误', 'error')
    elif len(new_password) < 4:
        flash(request, '新密码至少 4 个字符', 'error')
    elif new_password != confirm:
        flash(request, '两次输入的新密码不一致', 'error')
    else:
        db.execute('UPDATE users SET password = %s WHERE id = %s',
                   (generate_password_hash(new_password), user['id']))
        db.log_action(user['id'], '修改密码', '用户修改了自己的密码')
        flash(request, '密码修改成功', 'success')
    return RedirectResponse('/profile', status_code=303)


@app.get('/feedback', response_class=HTMLResponse)
def feedback(request: Request):
    user = current_user(request)
    if user is None:
        return login_redirect(request)
    items = db.query('SELECT * FROM feedback WHERE user_id = %s ORDER BY id DESC', (user['id'],))
    return templates.TemplateResponse(request, 'feedback.html', {'user': user, 'items': items})


@app.post('/feedback')
async def feedback_post(request: Request):
    user = current_user(request)
    if user is None:
        return login_redirect(request)
    form = await request.form()
    content = str(form.get('content', '')).strip()
    if len(content) < 2:
        flash(request, '反馈内容太短', 'error')
    else:
        db.execute('INSERT INTO feedback (user_id, content, status, created_at) '
                   'VALUES (%s, %s, %s, %s)', (user['id'], content, '待处理', db.now()))
        db.log_action(user['id'], '反馈', content[:50])
        flash(request, '反馈已提交', 'success')
    return RedirectResponse('/feedback', status_code=303)


# ==================== 管理员端 ====================
def admin_ok(request: Request):
    user = current_user(request)
    return user is not None and user['role'] == 'admin'


@app.get('/admin', response_class=HTMLResponse)
def admin_dashboard(request: Request):
    user = current_user(request)
    if not admin_ok(request):
        return login_redirect(request)

    users_count = db.query_one('SELECT COUNT(*) AS c FROM users')['c']
    records_count = db.query_one('SELECT COUNT(*) AS c FROM records')['c']
    today = db.now()[:10]
    today_count = db.query_one('SELECT COUNT(*) AS c FROM records WHERE created_at LIKE %s',
                               (today + '%',))['c']
    feedback_count = db.query_one(
        "SELECT COUNT(*) AS c FROM feedback WHERE status = '待处理'")['c']
    distribution = db.class_distribution()
    recent = db.query('SELECT r.*, u.username FROM records r LEFT JOIN users u ON u.id = r.user_id '
                      'ORDER BY r.id DESC LIMIT 10')
    logs = db.query('SELECT l.*, u.username FROM logs l LEFT JOIN users u ON u.id = l.user_id '
                    'ORDER BY l.id DESC LIMIT 8')
    return templates.TemplateResponse(request, 'admin.html', {
        'user': user, 'tab': 'dashboard', 'users_count': users_count,
        'records_count': records_count, 'today_count': today_count,
        'feedback_count': feedback_count, 'distribution': distribution,
        'recent': recent, 'logs': logs, 'model_info': predictor.model_info(),
        'mode_labels': MODE_LABELS, 'default_mode': get_default_mode(),
    })


@app.get('/admin/users', response_class=HTMLResponse)
def admin_users(request: Request, q: str = ''):
    user = current_user(request)
    if not admin_ok(request):
        return login_redirect(request)
    if q:
        users = db.query('SELECT * FROM users WHERE username LIKE %s ORDER BY id', ('%' + q + '%',))
    else:
        users = db.query('SELECT * FROM users ORDER BY id')
    return templates.TemplateResponse(request, 'admin.html', {
        'user': user, 'tab': 'users', 'users': users, 'keyword': q,
    })


@app.post('/admin/users/{user_id}/{action}')
def admin_user_action(request: Request, user_id: int, action: str):
    user = current_user(request)
    if not admin_ok(request):
        return login_redirect(request)
    target = db.query_one('SELECT * FROM users WHERE id = %s', (user_id,))
    if target is None:
        flash(request, '用户不存在', 'error')
        return RedirectResponse('/admin/users', status_code=303)
    if target['id'] == user['id']:
        flash(request, '不能操作当前登录的管理员账号', 'error')
        return RedirectResponse('/admin/users', status_code=303)

    if action == 'toggle':
        new_state = 0 if target['is_active'] else 1
        db.execute('UPDATE users SET is_active = %s WHERE id = %s', (new_state, user_id))
        db.log_action(user['id'], '用户管理',
                      f'{"启用" if new_state else "禁用"} 用户 {target["username"]}')
        flash(request, '已' + ('启用' if new_state else '禁用'), 'success')
    elif action == 'reset':
        db.execute('UPDATE users SET password = %s WHERE id = %s',
                   (generate_password_hash('123456'), user_id))
        db.log_action(user['id'], '用户管理', f'重置 {target["username"]} 的密码')
        flash(request, '密码已重置为 123456', 'success')
    elif action == 'delete':
        db.execute('DELETE FROM records WHERE user_id = %s', (user_id,))
        db.execute('DELETE FROM feedback WHERE user_id = %s', (user_id,))
        db.execute('DELETE FROM users WHERE id = %s', (user_id,))
        db.log_action(user['id'], '用户管理', f'删除用户 {target["username"]}')
        flash(request, '用户已删除', 'success')
    return RedirectResponse('/admin/users', status_code=303)


@app.get('/admin/records', response_class=HTMLResponse)
def admin_records(request: Request, page: int = 1, predicted: str = ''):
    user = current_user(request)
    if not admin_ok(request):
        return login_redirect(request)
    predicted = (predicted or '').strip()
    total = db.count_records(predicted=predicted)
    page, pages, _ = paginate(total, page, 12)
    records = db.list_records(page=page, per_page=12, predicted=predicted)
    classes = [row['predicted'] for row in db.query('SELECT DISTINCT predicted FROM records')]
    return templates.TemplateResponse(request, 'admin.html', {
        'user': user, 'tab': 'records', 'records': records, 'page': page,
        'pages': pages, 'total': total, 'predicted': predicted,
        'classes': classes, 'mode_labels': MODE_LABELS,
    })


@app.get('/admin/records/export')
def admin_export(request: Request):
    if not admin_ok(request):
        return login_redirect(request)
    rows = db.query('SELECT r.id, u.username, r.mode, r.predicted, r.confidence, r.created_at '
                    'FROM records r LEFT JOIN users u ON u.id = r.user_id ORDER BY r.id DESC')
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(['ID', '用户', '预测模式', '预测结果', '置信度(%)', '时间'])
    for row in rows:
        writer.writerow([row['id'], row['username'], row['mode'], row['predicted'],
                         row['confidence'], row['created_at']])
    content = '\ufeff' + buffer.getvalue()
    return Response(content, media_type='text/csv',
                    headers={'Content-Disposition': 'attachment; filename=records.csv'})


@app.get('/admin/models', response_class=HTMLResponse)
def admin_models(request: Request):
    user = current_user(request)
    if not admin_ok(request):
        return login_redirect(request)
    return templates.TemplateResponse(request, 'admin.html', {
        'user': user, 'tab': 'models', 'model_info': predictor.model_info(),
        'mode_labels': MODE_LABELS, 'default_mode': get_default_mode(),
        'available_modes': predictor.available_modes(),
    })


@app.post('/admin/models/upload')
async def admin_upload_model(request: Request, role: str = Form('cnn'),
                             model_file: UploadFile = File(None)):
    user = current_user(request)
    if not admin_ok(request):
        return login_redirect(request)

    if model_file is None or not (model_file.filename or '').endswith('.pth'):
        flash(request, '请选择 .pth 模型文件', 'error')
        return RedirectResponse('/admin/models', status_code=303)

    filename_map = {
        'cnn': 'stationery_classification_model.pth',
        'student': 'distilled_stationery_model.pth',
        'resnet': 'resnet18_stationery_model.pth',
        'resnet_student': 'distilled_resnet18_model.pth',
        'alexnet': 'alexnet_stationery_model.pth',
        'alexnet_student': 'distilled_alexnet_model.pth',
        'resnet50': 'resnet50_stationery_model.pth',
        'resnet50_scratch': 'resnet50_scratch_stationery_model.pth',
    }
    filename = filename_map.get(role, 'stationery_classification_model.pth')
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, filename), 'wb') as f:
        f.write(model_file.file.read())
    db.log_action(user['id'], '模型管理', f'上传并替换 {filename}')
    flash(request, '模型已上传并生效', 'success')
    return RedirectResponse('/admin/models', status_code=303)


@app.post('/admin/models/default')
async def admin_default_mode(request: Request):
    user = current_user(request)
    if not admin_ok(request):
        return login_redirect(request)
    form = await request.form()
    mode = str(form.get('mode', 'ensemble'))
    if mode not in MODE_LABELS:
        flash(request, '模式不合法', 'error')
    else:
        set_default_mode(mode)
        db.log_action(user['id'], '模型管理', f'默认模式改为 {MODE_LABELS[mode]}')
        flash(request, '默认预测模式已更新', 'success')
    return RedirectResponse('/admin/models', status_code=303)


@app.get('/admin/feedback', response_class=HTMLResponse)
def admin_feedback(request: Request):
    user = current_user(request)
    if not admin_ok(request):
        return login_redirect(request)
    items = db.query('SELECT f.*, u.username FROM feedback f LEFT JOIN users u ON u.id = f.user_id '
                     'ORDER BY f.id DESC')
    return templates.TemplateResponse(request, 'admin.html', {
        'user': user, 'tab': 'feedback', 'items': items,
    })


@app.post('/admin/feedback/{feedback_id}/done')
def admin_feedback_done(request: Request, feedback_id: int):
    user = current_user(request)
    if not admin_ok(request):
        return login_redirect(request)
    db.execute("UPDATE feedback SET status = '已处理' WHERE id = %s", (feedback_id,))
    db.log_action(user['id'], '反馈管理', f'处理反馈 #{feedback_id}')
    flash(request, '已标记为处理完成', 'success')
    return RedirectResponse('/admin/feedback', status_code=303)


@app.get('/admin/logs', response_class=HTMLResponse)
def admin_logs(request: Request):
    user = current_user(request)
    if not admin_ok(request):
        return login_redirect(request)
    logs = db.query('SELECT l.*, u.username FROM logs l LEFT JOIN users u ON u.id = l.user_id '
                    'ORDER BY l.id DESC LIMIT 200')
    return templates.TemplateResponse(request, 'admin.html', {
        'user': user, 'tab': 'logs', 'logs': logs,
    })


# ==================== 错误页 ====================
@app.exception_handler(404)
async def not_found(request: Request, exc):
    return templates.TemplateResponse(request, 'error.html',
                                      {'code': 404, 'message': '页面不存在'}, status_code=404)


@app.exception_handler(500)
async def server_error(request: Request, exc):
    return templates.TemplateResponse(request, 'error.html',
                                      {'code': 500, 'message': '服务器内部错误'}, status_code=500)


if __name__ == '__main__':
    import uvicorn
    print('FastAPI 网页版启动：http://127.0.0.1:5001')
    print('管理员账号：admin / admin123')
    uvicorn.run('app:app', host='0.0.0.0', port=5001, reload=False)
