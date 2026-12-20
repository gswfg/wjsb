import hashlib
import hmac

from werkzeug.security import check_password_hash, generate_password_hash

from config import SESSION_SECRET

REMEMBER_COOKIE = 'wj_remember'
REMEMBER_MAX_AGE = 7 * 24 * 3600  # 7 天


def make_remember_token(user_id: int) -> str:
    """生成带签名的「记住我」Cookie 值，防止伪造用户 ID"""
    uid = str(user_id)
    sig = hmac.new(SESSION_SECRET.encode(), uid.encode(), hashlib.sha256).hexdigest()
    return f'{uid}.{sig}'


def verify_remember_token(token: str):
    """校验签名并返回用户 ID，无效返回 None"""
    if not token or '.' not in token:
        return None
    uid, sig = token.rsplit('.', 1)
    if not uid.isdigit():
        return None
    expected = hmac.new(SESSION_SECRET.encode(), uid.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    return int(uid)


def hash_password(password: str) -> str:
    return generate_password_hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    return check_password_hash(password_hash, password)
