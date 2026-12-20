"""图片感知哈希：用于「纠错记忆」识别同一张或轻微变形的相似图。"""

from PIL import Image

HASH_SIZE = 8
DEFAULT_MAX_DIST = 8  # 64 位汉明距离阈值，同一张图重传/压缩通常 <= 5


def dhash(pil, hash_size=HASH_SIZE):
    """差值哈希，返回 64 位整数。对缩放、轻微压缩、格式转换鲁棒。"""
    if not isinstance(pil, Image.Image):
        pil = Image.open(pil)
    gray = pil.convert('L').resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    px = list(gray.getdata())
    bits = 0
    for row in range(hash_size):
        for col in range(hash_size):
            left = px[row * (hash_size + 1) + col]
            right = px[row * (hash_size + 1) + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def hash_to_hex(value):
    return format(value, '016x')


def hex_to_hash(text):
    try:
        return int(str(text), 16)
    except (ValueError, TypeError):
        return None


def hamming(a, b):
    return bin(a ^ b).count('1')


def find_correction(db, pil, correction_model, max_dist=DEFAULT_MAX_DIST):
    """在生效的纠错记忆里找与图片最相似的一条，返回 (记录, 距离)；没命中返回 (None, None)。"""
    target = dhash(pil)
    best, best_dist = None, max_dist + 1
    for row in db.query(correction_model).filter(correction_model.status == '生效').all():
        saved = hex_to_hash(row.img_hash)
        if saved is None:
            continue
        dist = hamming(target, saved)
        if dist < best_dist:
            best, best_dist = row, dist
    return (best, best_dist) if best is not None else (None, None)
