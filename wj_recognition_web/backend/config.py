import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))            # wj_recognition_web/backend
WEB_ROOT = os.path.dirname(BASE_DIR)                              # wj_recognition_web
WORKSPACE_DIR = os.path.dirname(WEB_ROOT)                         # 文具分类（项目根目录）
RECOGNITION_DIR = os.path.join(WORKSPACE_DIR, 'wj_recognition')

# 读取 .env（装了 python-dotenv 才会生效，没有也能用默认值）
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(BASE_DIR, '.env'))
except Exception:
    pass

MYSQL_HOST = os.environ.get('MYSQL_HOST', '127.0.0.1')
MYSQL_PORT = int(os.environ.get('MYSQL_PORT', '3306'))
MYSQL_USER = os.environ.get('MYSQL_USER', 'root')
MYSQL_PASSWORD = os.environ.get('MYSQL_PASSWORD', '123456')
MYSQL_DATABASE = os.environ.get('MYSQL_DATABASE', 'fastapi_db')

MODEL_DIR = os.path.join(RECOGNITION_DIR, 'models')
UPLOAD_DIR = os.path.join(BASE_DIR, 'media')
DEFAULT_MODE_FILE = os.path.join(BASE_DIR, 'data', 'default_mode.txt')
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(os.path.dirname(DEFAULT_MODE_FILE), exist_ok=True)

SESSION_SECRET = os.environ.get('SESSION_SECRET', 'stationery-web-secret-2026')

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
    'resnet101': 'ResNet101（微调）',
    'ensemble': '八模型集成',
}

MODEL_FILENAME_MAP = {
    'cnn': 'stationery_classification_model.pth',
    'student': 'distilled_stationery_model.pth',
    'resnet': 'resnet18_stationery_model.pth',
    'resnet_student': 'distilled_resnet18_model.pth',
    'alexnet': 'alexnet_stationery_model.pth',
    'alexnet_student': 'distilled_alexnet_model.pth',
    'resnet50': 'resnet50_stationery_model.pth',
    'resnet50_scratch': 'resnet50_scratch_stationery_model.pth',
    'resnet101': 'resnet101_stationery_model.pth',
}

FRONTEND_DIST = os.path.join(WEB_ROOT, 'frontend', 'dist')
