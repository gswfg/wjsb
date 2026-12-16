import os
import sys
import time

import pymysql
from werkzeug.security import generate_password_hash

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mysql_config import (MYSQL_HOST, MYSQL_PORT, MYSQL_USER,
                          MYSQL_PASSWORD, MYSQL_DATABASE)  # noqa: E402


def connect(with_db=True):
    kwargs = dict(host=MYSQL_HOST, port=MYSQL_PORT, user=MYSQL_USER,
                  password=MYSQL_PASSWORD, charset='utf8mb4',
                  cursorclass=pymysql.cursors.DictCursor, autocommit=True)
    if with_db:
        kwargs['database'] = MYSQL_DATABASE
    return pymysql.connect(**kwargs)


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def query(sql, args=()):
    conn = connect()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, args)
            return list(cur.fetchall())
    finally:
        conn.close()


def query_one(sql, args=()):
    rows = query(sql, args)
    return rows[0] if rows else None


def execute(sql, args=()):
    conn = connect()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, args)
            return cur.lastrowid
    finally:
        conn.close()


def init_db():
    # 数据库不存在就先创建
    conn = pymysql.connect(host=MYSQL_HOST, port=MYSQL_PORT, user=MYSQL_USER,
                           password=MYSQL_PASSWORD, charset='utf8mb4', autocommit=True)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE DATABASE IF NOT EXISTS `%s` CHARACTER SET utf8mb4 "
                "COLLATE utf8mb4_unicode_ci" % MYSQL_DATABASE)
    finally:
        conn.close()

    conn = connect()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    username VARCHAR(64) UNIQUE NOT NULL,
                    password VARCHAR(255) NOT NULL,
                    role VARCHAR(16) NOT NULL DEFAULT 'user',
                    is_active TINYINT NOT NULL DEFAULT 1,
                    created_at VARCHAR(32) NOT NULL
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS records (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    user_id INT NOT NULL,
                    mode VARCHAR(32) NOT NULL,
                    predicted VARCHAR(64) NOT NULL,
                    confidence DOUBLE NOT NULL,
                    image VARCHAR(255) NOT NULL,
                    created_at VARCHAR(32) NOT NULL,
                    INDEX idx_user (user_id)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    user_id INT NOT NULL,
                    content TEXT NOT NULL,
                    status VARCHAR(16) NOT NULL DEFAULT '待处理',
                    created_at VARCHAR(32) NOT NULL
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS logs (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    user_id INT NULL,
                    action VARCHAR(64) NOT NULL,
                    detail TEXT,
                    created_at VARCHAR(32) NOT NULL
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """)
    finally:
        conn.close()

    if query_one('SELECT id FROM users WHERE username = %s', ('admin',)) is None:
        execute('INSERT INTO users (username, password, role, is_active, created_at) '
                'VALUES (%s, %s, %s, %s, %s)',
                ('admin', generate_password_hash('admin123'), 'admin', 1, now()))


def log_action(user_id, action, detail=''):
    execute('INSERT INTO logs (user_id, action, detail, created_at) VALUES (%s, %s, %s, %s)',
            (user_id, action, detail, now()))


def list_records(page=1, per_page=10, user_id=None, predicted=None):
    offset = (page - 1) * per_page
    sql = ('SELECT r.*, u.username FROM records r '
           'LEFT JOIN users u ON u.id = r.user_id WHERE 1 = 1')
    args = []
    if user_id is not None:
        sql += ' AND r.user_id = %s'
        args.append(user_id)
    if predicted:
        sql += ' AND r.predicted = %s'
        args.append(predicted)
    sql += ' ORDER BY r.id DESC LIMIT %s OFFSET %s'
    args.extend([per_page, offset])
    return query(sql, args)


def count_records(user_id=None, predicted=None):
    sql = 'SELECT COUNT(*) AS c FROM records WHERE 1 = 1'
    args = []
    if user_id is not None:
        sql += ' AND user_id = %s'
        args.append(user_id)
    if predicted:
        sql += ' AND predicted = %s'
        args.append(predicted)
    return query_one(sql, args)['c']


def class_distribution(user_id=None):
    sql = 'SELECT predicted, COUNT(*) AS c FROM records'
    args = []
    if user_id is not None:
        sql += ' WHERE user_id = %s'
        args.append(user_id)
    sql += ' GROUP BY predicted ORDER BY c DESC'
    return query(sql, args)
