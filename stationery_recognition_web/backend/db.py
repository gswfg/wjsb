import os
import sqlite3
import time

from werkzeug.security import generate_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
DB_PATH = os.path.join(DATA_DIR, 'app.db')


def connect():
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def query(sql, args=()):
    with connect() as conn:
        rows = conn.execute(sql, args).fetchall()
    return [dict(row) for row in rows]


def query_one(sql, args=()):
    rows = query(sql, args)
    return rows[0] if rows else None


def execute(sql, args=()):
    with connect() as conn:
        cursor = conn.execute(sql, args)
        conn.commit()
        return cursor.lastrowid


def init_db():
    with connect() as conn:
        conn.executescript('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            mode TEXT NOT NULL,
            predicted TEXT NOT NULL,
            confidence REAL NOT NULL,
            image TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            content TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT '待处理',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            action TEXT NOT NULL,
            detail TEXT,
            created_at TEXT NOT NULL
        );
        ''')
        conn.commit()

    # 初始化管理员账号 admin / admin123
    if query_one('SELECT id FROM users WHERE username = ?', ('admin',)) is None:
        execute('INSERT INTO users (username, password, role, is_active, created_at) VALUES (?, ?, ?, ?, ?)',
                ('admin', generate_password_hash('admin123'), 'admin', 1, now()))


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def log_action(user_id, action, detail=''):
    execute('INSERT INTO logs (user_id, action, detail, created_at) VALUES (?, ?, ?, ?)',
            (user_id, action, detail, now()))


def list_records(page=1, per_page=10, user_id=None, predicted=None):
    offset = (page - 1) * per_page
    sql = ('SELECT r.*, u.username FROM records r '
           'LEFT JOIN users u ON u.id = r.user_id WHERE 1 = 1')
    args = []

    if user_id is not None:
        sql += ' AND r.user_id = ?'
        args.append(user_id)
    if predicted:
        sql += ' AND r.predicted = ?'
        args.append(predicted)

    sql += ' ORDER BY r.id DESC LIMIT ? OFFSET ?'
    args.extend([per_page, offset])
    return query(sql, args)


def count_records(user_id=None, predicted=None):
    sql = 'SELECT COUNT(*) AS c FROM records WHERE 1 = 1'
    args = []
    if user_id is not None:
        sql += ' AND user_id = ?'
        args.append(user_id)
    if predicted:
        sql += ' AND predicted = ?'
        args.append(predicted)
    return query_one(sql, args)['c']


def class_distribution(user_id=None):
    sql = 'SELECT predicted, COUNT(*) AS c FROM records'
    args = []
    if user_id is not None:
        sql += ' WHERE user_id = ?'
        args.append(user_id)
    sql += ' GROUP BY predicted ORDER BY c DESC'
    return query(sql, args)
