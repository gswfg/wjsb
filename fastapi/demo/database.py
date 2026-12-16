import os
import sys
from urllib.parse import quote_plus

import pymysql
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

# 读取 fastapi/mysql_config.py 里的 MySQL 配置
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mysql_config import (MYSQL_HOST, MYSQL_PORT, MYSQL_USER,
                          MYSQL_PASSWORD, MYSQL_DATABASE)  # noqa: E402


def ensure_database():
    """数据库不存在时先创建"""
    conn = pymysql.connect(host=MYSQL_HOST, port=MYSQL_PORT, user=MYSQL_USER,
                           password=MYSQL_PASSWORD, charset='utf8mb4', autocommit=True)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE DATABASE IF NOT EXISTS `%s` CHARACTER SET utf8mb4 "
                "COLLATE utf8mb4_unicode_ci" % MYSQL_DATABASE)
    finally:
        conn.close()


ensure_database()

DATABASE_URL = (
    f'mysql+pymysql://{MYSQL_USER}:{quote_plus(MYSQL_PASSWORD)}@'
    f'{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4'
)

engine = create_engine(DATABASE_URL, echo=False, pool_pre_ping=True, pool_recycle=3600)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """FastAPI 依赖：每个请求一个数据库会话，用完关闭"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
