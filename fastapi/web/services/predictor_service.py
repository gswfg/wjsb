import os

from config import DEFAULT_MODE_FILE, MODE_LABELS, MODEL_DIR

from predictor import Predictor  # noqa: E402  config 已把旧 backend 加进 sys.path

_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        _predictor = Predictor(MODEL_DIR)
    return _predictor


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
