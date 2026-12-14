import base64
import csv
import sys
import io
import os
import uuid

from flask import (Flask, render_template, request, redirect, url_for, session,
                   jsonify, send_from_directory, flash, Response)
from werkzeug.security import check_password_hash, generate_password_hash
from PIL import Image

import db
from predictor import Predictor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.dirname(BASE_DIR)
PROJECT_DIR = os.path.dirname(WEB_DIR)
MODEL_DIR = os.path.join(PROJECT_DIR, 'models')
UPLOAD_DIR = os.path.join(BASE_DIR, 'data', 'uploads')
DEFAULT_MODE_FILE = os.path.join(BASE_DIR, 'data', 'default_mode.txt')

os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(
    __name__,
    template_folder=os.path.join(WEB_DIR, 'frontend', 'templates'),
    static_folder=os.path.join(WEB_DIR, 'frontend', 'static'),
    static_url_path='/static',
)
app.secret_key = 'stationery-web-secret-2026'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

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


# ==================== 工具函数 ====================
def current_user():
    user_id = session.get('user_id')
    if not user_id:
        return None
    return db.query_one('SELECT * FROM users WHERE id = ?', (user_id,))


def login_required(view):
    def wrapper(*args, **kwargs):
        user = current_user()
        if user is None:
            flash('请先登录', 'warning')
            return redirect(url_for('login', next=request.path))
        return view(*args, **kwargs)
    wrapper.__name__ = view.__name__
    return wrapper


def admin_required(view):
    def wrapper(*args, **kwargs):
        user = current_user()
        if user is None or user['role'] != 'admin':
            flash('需要管理员权限', 'warning')
            return redirect(url_for('login', next=request.path))
        return view(*args, **kwargs)
    wrapper.__name__ = view.__name__
    return wrapper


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


def save_uploaded_image(file_storage):
    ext = os.path.splitext(file_storage.filename or '')[1].lower()
    if ext not in ALLOWED_EXTS:
        ext = '.jpg'
    filename = uuid.uuid4().hex + ext
    path = os.path.join(UPLOAD_DIR, filename)
    file_storage.save(path)
    return filename, path


def save_base64_image(data_url):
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
@app.route('/')
@login_required
def index():
    user = current_user()
    recent = db.query(
        'SELECT * FROM records WHERE user_id = ? ORDER BY id DESC LIMIT 6', (user['id'],))
    return render_template('index.html', user=user, recent=recent,
                           modes=MODE_LABELS, default_mode=get_default_mode(),
                           model_info=predictor.model_info())


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip().lower()
        password = request.form.get('password', '')

        user = db.query_one('SELECT * FROM users WHERE lower(username) = ?', (username,))
        if user is None or not check_password_hash(user['password'], password):
            flash('用户名或密码错误', 'error')
        elif not user['is_active']:
            flash('该账号已被禁用，请联系管理员', 'error')
        else:
            session['user_id'] = user['id']
            db.log_action(user['id'], '登录', f'用户 {user["username"]} 登录成功')
            flash('登录成功', 'success')
            next_url = request.args.get('next')
            if user['role'] == 'admin':
                return redirect(next_url or url_for('admin_dashboard'))
            return redirect(next_url or url_for('index'))

    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username', '').strip().lower()
        password = request.form.get('password', '')
        confirm = request.form.get('confirm', '')

        if len(username) < 3:
            flash('用户名至少 3 个字符', 'error')
        elif len(password) < 4:
            flash('密码至少 4 个字符', 'error')
        elif password != confirm:
            flash('两次输入的密码不一致', 'error')
        elif db.query_one('SELECT id FROM users WHERE lower(username) = ?', (username,)):
            flash('用户名已存在', 'error')
        else:
            db.execute(
                'INSERT INTO users (username, password, role, is_active, created_at) VALUES (?, ?, ?, ?, ?)',
                (username, generate_password_hash(password), 'user', 1, db.now()))
            flash('注册成功，请登录', 'success')
            return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/logout')
def logout():
    user = current_user()
    if user:
        db.log_action(user['id'], '退出', f'用户 {user["username"]} 退出登录')
    session.clear()
    flash('已退出登录', 'success')
    return redirect(url_for('login'))


@app.route('/api/predict', methods=['POST'])
@login_required
def api_predict():
    user = current_user()
    mode = request.form.get('mode', get_default_mode())

    try:
        if 'image' in request.files and request.files['image'].filename:
            filename, path = save_uploaded_image(request.files['image'])
        elif request.form.get('image_data'):
            filename, path = save_base64_image(request.form['image_data'])
        else:
            return jsonify({'ok': False, 'error': '没有收到图片'}), 400

        image = Image.open(path).convert('RGB')
        result = predictor.predict(image, mode)

        if result is None:
            return jsonify({'ok': False, 'error': '模型未加载，无法预测'}), 500

        db.execute(
            'INSERT INTO records (user_id, mode, predicted, confidence, image, created_at) '
            'VALUES (?, ?, ?, ?, ?, ?)',
            (user['id'], result['mode'], result['class'], result['confidence'], filename, db.now()))
        db.log_action(user['id'], '预测',
                      f'{MODE_LABELS.get(result["mode"], result["mode"])} 预测为 {result["class"]}')

        return jsonify({
            'ok': True,
            'class': result['class'],
            'confidence': result['confidence'],
            'mode': result['mode'],
            'mode_label': MODE_LABELS.get(result['mode'], result['mode']),
            'probs': result['probs'],
            'image_url': url_for('uploaded_file', filename=filename),
        })
    except Exception as e:
        return jsonify({'ok': False, 'error': f'预测失败：{e}'}), 500


@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.route('/history')
@login_required
def history():
    user = current_user()
    page = request.args.get('page', 1, type=int)
    total = db.count_records(user_id=user['id'])
    page, pages, offset = paginate(total, page, 8)
    records = db.query(
        'SELECT * FROM records WHERE user_id = ? ORDER BY id DESC LIMIT 8 OFFSET ?',
        (user['id'], offset))
    stats = db.class_distribution(user_id=user['id'])
    return render_template('history.html', user=user, records=records, page=page, pages=pages,
                           total=total, stats=stats, mode_labels=MODE_LABELS)


@app.route('/history/<int:record_id>/delete', methods=['POST'])
@login_required
def delete_record(record_id):
    user = current_user()
    record = db.query_one('SELECT * FROM records WHERE id = ? AND user_id = ?',
                          (record_id, user['id']))
    if record:
        db.execute('DELETE FROM records WHERE id = ?', (record_id,))
        flash('记录已删除', 'success')
    else:
        flash('记录不存在', 'error')
    return redirect(url_for('history'))


@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    user = current_user()
    if request.method == 'POST':
        old = request.form.get('old_password', '')
        new = request.form.get('new_password', '')
        confirm = request.form.get('confirm', '')

        if not check_password_hash(user['password'], old):
            flash('原密码错误', 'error')
        elif len(new) < 4:
            flash('新密码至少 4 个字符', 'error')
        elif new != confirm:
            flash('两次输入的新密码不一致', 'error')
        else:
            db.execute('UPDATE users SET password = ? WHERE id = ?',
                       (generate_password_hash(new), user['id']))
            db.log_action(user['id'], '修改密码', '用户修改了自己的密码')
            flash('密码修改成功', 'success')
            return redirect(url_for('profile'))

    total = db.count_records(user_id=user['id'])
    stats = db.class_distribution(user_id=user['id'])
    feedbacks = db.query('SELECT * FROM feedback WHERE user_id = ? ORDER BY id DESC',
                         (user['id'],))
    return render_template('profile.html', user=user, total=total, stats=stats,
                           feedbacks=feedbacks)


@app.route('/feedback', methods=['GET', 'POST'])
@login_required
def feedback():
    user = current_user()
    if request.method == 'POST':
        content = request.form.get('content', '').strip()
        if len(content) < 2:
            flash('反馈内容太短', 'error')
        else:
            db.execute('INSERT INTO feedback (user_id, content, status, created_at) '
                       'VALUES (?, ?, ?, ?)', (user['id'], content, '待处理', db.now()))
            db.log_action(user['id'], '反馈', content[:50])
            flash('反馈已提交', 'success')
            return redirect(url_for('feedback'))

    items = db.query('SELECT * FROM feedback WHERE user_id = ? ORDER BY id DESC', (user['id'],))
    return render_template('feedback.html', user=user, items=items)


# ==================== 管理员端 ====================
@app.route('/admin')
@admin_required
def admin_dashboard():
    user = current_user()
    users_count = db.query_one('SELECT COUNT(*) AS c FROM users')['c']
    records_count = db.query_one('SELECT COUNT(*) AS c FROM records')['c']
    today = db.now()[:10]
    today_count = db.query_one(
        'SELECT COUNT(*) AS c FROM records WHERE created_at LIKE ?', (today + '%',))['c']
    feedback_count = db.query_one(
        "SELECT COUNT(*) AS c FROM feedback WHERE status = '待处理'")['c']

    distribution = db.class_distribution()
    recent = db.query(
        'SELECT r.*, u.username FROM records r LEFT JOIN users u ON u.id = r.user_id '
        'ORDER BY r.id DESC LIMIT 10')
    logs = db.query(
        'SELECT l.*, u.username FROM logs l LEFT JOIN users u ON u.id = l.user_id '
        'ORDER BY l.id DESC LIMIT 8')

    return render_template('admin.html', user=user, tab='dashboard',
                           users_count=users_count, records_count=records_count,
                           today_count=today_count, feedback_count=feedback_count,
                           distribution=distribution, recent=recent, logs=logs,
                           model_info=predictor.model_info(), mode_labels=MODE_LABELS,
                           default_mode=get_default_mode())


@app.route('/admin/users')
@admin_required
def admin_users():
    user = current_user()
    keyword = request.args.get('q', '').strip()
    if keyword:
        users = db.query('SELECT * FROM users WHERE username LIKE ? ORDER BY id',
                         ('%' + keyword + '%',))
    else:
        users = db.query('SELECT * FROM users ORDER BY id')
    return render_template('admin.html', user=user, tab='users', users=users, keyword=keyword)


@app.route('/admin/users/<int:user_id>/<action>', methods=['POST'])
@admin_required
def admin_user_action(user_id, action):
    user = current_user()
    target = db.query_one('SELECT * FROM users WHERE id = ?', (user_id,))
    if target is None:
        flash('用户不存在', 'error')
        return redirect(url_for('admin_users'))

    if target['id'] == user['id']:
        flash('不能操作当前登录的管理员账号', 'error')
        return redirect(url_for('admin_users'))

    if action == 'toggle':
        new_state = 0 if target['is_active'] else 1
        db.execute('UPDATE users SET is_active = ? WHERE id = ?', (new_state, user_id))
        db.log_action(user['id'], '用户管理',
                      f'{"启用" if new_state else "禁用"} 用户 {target["username"]}')
        flash('已' + ('启用' if new_state else '禁用'), 'success')
    elif action == 'reset':
        db.execute('UPDATE users SET password = ? WHERE id = ?',
                   (generate_password_hash('123456'), user_id))
        db.log_action(user['id'], '用户管理', f'重置 {target["username"]} 的密码')
        flash('密码已重置为 123456', 'success')
    elif action == 'delete':
        db.execute('DELETE FROM records WHERE user_id = ?', (user_id,))
        db.execute('DELETE FROM feedback WHERE user_id = ?', (user_id,))
        db.execute('DELETE FROM users WHERE id = ?', (user_id,))
        db.log_action(user['id'], '用户管理', f'删除用户 {target["username"]}')
        flash('用户已删除', 'success')

    return redirect(url_for('admin_users'))


@app.route('/admin/records')
@admin_required
def admin_records():
    user = current_user()
    page = request.args.get('page', 1, type=int)
    predicted = request.args.get('predicted', '').strip()
    total = db.count_records(predicted=predicted)
    page, pages, offset = paginate(total, page, 12)
    records = db.list_records(page=page, per_page=12, predicted=predicted)
    classes = [row['predicted'] for row in db.query('SELECT DISTINCT predicted FROM records')]
    return render_template('admin.html', user=user, tab='records', records=records,
                           page=page, pages=pages, total=total, predicted=predicted,
                           classes=classes, mode_labels=MODE_LABELS)


@app.route('/admin/records/export')
@admin_required
def admin_export():
    rows = db.query(
        'SELECT r.id, u.username, r.mode, r.predicted, r.confidence, r.created_at '
        'FROM records r LEFT JOIN users u ON u.id = r.user_id ORDER BY r.id DESC')

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(['ID', '用户', '预测模式', '预测结果', '置信度(%)', '时间'])
    for row in rows:
        writer.writerow([row['id'], row['username'], row['mode'], row['predicted'],
                         row['confidence'], row['created_at']])

    content = '\ufeff' + buffer.getvalue()
    return Response(content, mimetype='text/csv',
                    headers={'Content-Disposition': 'attachment; filename=records.csv'})


@app.route('/admin/models')
@admin_required
def admin_models():
    user = current_user()
    return render_template('admin.html', user=user, tab='models',
                           model_info=predictor.model_info(), mode_labels=MODE_LABELS,
                           default_mode=get_default_mode(),
                           available_modes=predictor.available_modes())


@app.route('/admin/models/upload', methods=['POST'])
@admin_required
def admin_upload_model():
    user = current_user()
    role = request.form.get('role', 'teacher')
    file = request.files.get('model_file')

    if file is None or not file.filename.endswith('.pth'):
        flash('请选择 .pth 模型文件', 'error')
        return redirect(url_for('admin_models'))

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
    file.save(os.path.join(MODEL_DIR, filename))
    db.log_action(user['id'], '模型管理', f'上传并替换 {filename}')
    flash('模型已上传并生效', 'success')
    return redirect(url_for('admin_models'))


@app.route('/admin/models/default', methods=['POST'])
@admin_required
def admin_default_mode():
    user = current_user()
    mode = request.form.get('mode', 'ensemble')
    if mode not in MODE_LABELS:
        flash('模式不合法', 'error')
    else:
        set_default_mode(mode)
        db.log_action(user['id'], '模型管理', f'默认模式改为 {MODE_LABELS[mode]}')
        flash('默认预测模式已更新', 'success')
    return redirect(url_for('admin_models'))


@app.route('/admin/feedback')
@admin_required
def admin_feedback():
    user = current_user()
    items = db.query(
        'SELECT f.*, u.username FROM feedback f LEFT JOIN users u ON u.id = f.user_id '
        'ORDER BY f.id DESC')
    return render_template('admin.html', user=user, tab='feedback', items=items)


@app.route('/admin/feedback/<int:feedback_id>/done', methods=['POST'])
@admin_required
def admin_feedback_done(feedback_id):
    user = current_user()
    db.execute("UPDATE feedback SET status = '已处理' WHERE id = ?", (feedback_id,))
    db.log_action(user['id'], '反馈管理', f'处理反馈 #{feedback_id}')
    flash('已标记为处理完成', 'success')
    return redirect(url_for('admin_feedback'))


@app.route('/admin/logs')
@admin_required
def admin_logs():
    user = current_user()
    logs = db.query(
        'SELECT l.*, u.username FROM logs l LEFT JOIN users u ON u.id = l.user_id '
        'ORDER BY l.id DESC LIMIT 200')
    return render_template('admin.html', user=user, tab='logs', logs=logs)


# ==================== 错误页 ====================
@app.errorhandler(404)
def not_found(error):
    return render_template('error.html', code=404, message='页面不存在'), 404


@app.errorhandler(413)
def too_large(error):
    return render_template('error.html', code=413, message='图片太大，请上传 16MB 以内的图片'), 413


@app.errorhandler(500)
def server_error(error):
    return render_template('error.html', code=500, message='服务器内部错误'), 500


if __name__ == '__main__':
    # 摄像头需要 HTTPS 或 localhost；需要给手机/局域网使用时加 --https
    if '--https' in sys.argv:
        print('网页版启动（HTTPS）：https://127.0.0.1:5443')
        print('首次访问浏览器会提示证书不安全，点“继续访问”即可')
        print('管理员账号：admin / admin123')
        app.run(host='0.0.0.0', port=5443, debug=False, ssl_context='adhoc')
    else:
        print('网页版启动（HTTP）：http://127.0.0.1:5000')
        print('提示：摄像头只在 HTTPS 或 localhost 下可用；局域网访问请用 --https')
        print('管理员账号：admin / admin123')
        app.run(host='0.0.0.0', port=5000, debug=False)
