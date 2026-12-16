import os
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 项目根目录
WEB_DIR = os.path.join(ROOT, 'stationery_recognition_web')
SQLITE_PATH = os.path.join(WEB_DIR, 'backend', 'data', 'app.db')

sys.path.insert(0, os.path.join(ROOT, 'fastapi', 'web'))
import mysql_db as mdb  # noqa: E402


def main():
    mdb.init_db()
    if not os.path.isfile(SQLITE_PATH):
        print('SQLite 数据库不存在，跳过迁移：', SQLITE_PATH)
        return

    src = sqlite3.connect(SQLITE_PATH)
    src.row_factory = sqlite3.Row

    tables = {
        'users': ['id', 'username', 'password', 'role', 'is_active', 'created_at'],
        'records': ['id', 'user_id', 'mode', 'predicted', 'confidence', 'image', 'created_at'],
        'feedback': ['id', 'user_id', 'content', 'status', 'created_at'],
        'logs': ['id', 'user_id', 'action', 'detail', 'created_at'],
    }

    for table, columns in tables.items():
        rows = src.execute(f'SELECT * FROM {table}').fetchall()
        inserted = 0
        for row in rows:
            data = [row[c] for c in columns]
            placeholders = ', '.join(['%s'] * len(columns))
            sql = (f'INSERT IGNORE INTO {table} ({", ".join(columns)}) '
                   f'VALUES ({placeholders})')
            mdb.execute(sql, data)
            inserted += 1
        print(f'{table}: SQLite {len(rows)} 条，已写入 MySQL（重复的自动跳过）')

    src.close()
    print('迁移完成')


if __name__ == '__main__':
    main()
