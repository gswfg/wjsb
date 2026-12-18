import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QFileDialog, QMessageBox, QDialog, QLineEdit, QFormLayout,
    QComboBox
)

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 让 Qt 能找到平台插件（部分环境自动解析失败）
try:
    import PyQt5 as _PyQt5
    os.environ.setdefault(
        'QT_QPA_PLATFORM_PLUGIN_PATH',
        os.path.join(os.path.dirname(_PyQt5.__file__), 'Qt5', 'plugins'))
except Exception:
    pass

USER_INFO_PATH = 'user_info.txt'
FALLBACK_CLASSES = ['尺子', '本子', '杯子', '橡皮', '笔', '订书机']

# 三套模型，界面里可切换对比
MODEL_CHOICES = [
    ('四层 CNN（128）', 'models/stationery_classification_model.pth'),
    ('AlexNet（224）', 'models/alexnet_stationery_model.pth'),
    ('ResNet18（224）', 'models/resnet18_stationery_model.pth'),
    ('ResNet50（224）', 'models/resnet50_stationery_model.pth'),
    ('ResNet50 从零（224）', 'models/resnet50_scratch_stationery_model.pth'),
    ('ResNet101 微调（224）', 'models/resnet101_stationery_model.pth'),
]

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CNN_TRANSFORM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

BIG_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


class StationeryCNN(nn.Module):
    """四层卷积（与 3.train_cnn.py 一致）"""

    def __init__(self, num_classes=6):
        super(StationeryCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class StationeryResNet101(nn.Module):
    """ResNet101（微调，与 3.train_resnet101.py 一致）"""

    def __init__(self, num_classes=6):
        super(StationeryResNet101, self).__init__()
        self.backbone = models.resnet101(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class StationeryAlexNet(nn.Module):
    def __init__(self, num_classes=6):
        super(StationeryAlexNet, self).__init__()
        self.backbone = models.alexnet(weights=None)
        self.backbone.classifier[6] = nn.Linear(
            self.backbone.classifier[6].in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class StationeryResNet(nn.Module):
    def __init__(self, num_classes=6):
        super(StationeryResNet, self).__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class StationeryResNet50(nn.Module):
    def __init__(self, num_classes=6):
        super(StationeryResNet50, self).__init__()
        self.backbone = models.resnet50(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


def build_model(arch, num_classes):
    if arch == 'alexnet':
        return StationeryAlexNet(num_classes)
    if arch == 'resnet18':
        return StationeryResNet(num_classes)
    if arch in ('resnet50', 'resnet50_scratch'):
        return StationeryResNet50(num_classes)
    if arch == 'resnet101':
        return StationeryResNet101(num_classes)
    return StationeryCNN(num_classes)


def transform_for(arch):
    return CNN_TRANSFORM if arch == 'cnn' else BIG_TRANSFORM


def load_user_info(path=USER_INFO_PATH):
    users = {}
    if not os.path.exists(path):
        return {'admin': '123456'}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if ':' in line:
                username, password = line.split(':', 1)
            elif '/' in line:
                username, password = line.split('/', 1)
            elif ' ' in line:
                username, password = line.split(None, 1)
            else:
                continue
            users[username.strip().lower()] = password.strip()
    return users or {'admin': '123456'}


def load_model(model_path):
    if not os.path.exists(model_path):
        return None, FALLBACK_CLASSES, 'cnn', f'模型文件不存在：{model_path}'
    try:
        checkpoint = torch.load(model_path, map_location=DEVICE)
        class_names = checkpoint.get('class_names', FALLBACK_CLASSES)
        arch = checkpoint.get('arch', 'cnn')
        model = build_model(arch, len(class_names))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(DEVICE)
        model.eval()
        return model, class_names, arch, None
    except Exception as e:
        return None, FALLBACK_CLASSES, 'cnn', f'模型加载失败：{e}'


def open_camera_device():
    for index in (0, 1, 2):
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                for _ in range(5):
                    ok, _frame = cap.read()
                    if ok:
                        return cap, index
                    time.sleep(0.1)
            cap.release()
    return None, -1


class LoginDialog(QDialog):
    def __init__(self):
        super().__init__()
        self.users = load_user_info()
        self.setWindowTitle('文具识别系统 - 登录')
        self.setFixedSize(380, 200)

        layout = QVBoxLayout(self)
        title = QLabel('文具图像分类系统（PyQt5）')
        title.setFont(QFont('Microsoft YaHei', 12, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        form = QFormLayout()
        self.username = QLineEdit('admin')
        self.password = QLineEdit('123456')
        self.password.setEchoMode(QLineEdit.Password)
        form.addRow('用户名：', self.username)
        form.addRow('密  码：', self.password)
        layout.addLayout(form)

        buttons = QHBoxLayout()
        ok_button = QPushButton('登 录')
        cancel_button = QPushButton('取 消')
        ok_button.clicked.connect(self.check_login)
        cancel_button.clicked.connect(self.reject)
        buttons.addWidget(ok_button)
        buttons.addWidget(cancel_button)
        layout.addLayout(buttons)

        self.password.returnPressed.connect(self.check_login)

    def check_login(self):
        username = self.username.text().strip().lower()
        password = self.password.text().strip()
        if username in self.users and self.users[username] == password:
            self.accept()
        else:
            QMessageBox.warning(self, '登录失败', '用户名或密码错误！')


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = None
        self.class_names = FALLBACK_CLASSES
        self.arch = 'cnn'

        self.cap = None
        self.current_frame = None
        self.current_image = None
        self.frame_count = 0

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

        self.setWindowTitle('文具图像分类器（PyQt5）')
        self.resize(860, 800)
        self.build_ui()

        self.model_select.setCurrentIndex(1)   # 默认 AlexNet
        self.switch_model()

    def build_ui(self):
        central = QWidget()
        central.setObjectName('central')
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        title = QLabel('文具图像分类器')
        title.setFont(QFont('Microsoft YaHei', 16, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        self.preview = QLabel('未选择图片 / 未打开摄像头')
        self.preview.setFixedSize(780, 400)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setStyleSheet('background:#f0f0f0; border:1px solid #cccccc; color:#666666;')
        layout.addWidget(self.preview, alignment=Qt.AlignCenter)

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel('模型：'))
        self.model_select = QComboBox()
        for name, _path in MODEL_CHOICES:
            self.model_select.addItem(name)
        self.model_select.currentIndexChanged.connect(self.switch_model)
        model_row.addWidget(self.model_select)
        model_row.addStretch()
        layout.addLayout(model_row)

        self.status_label = QLabel('状态：未选择图片 / 未打开摄像头')
        self.status_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.status_label)

        self.result_label = QLabel('识别结果：无')
        self.result_label.setFont(QFont('Microsoft YaHei', 14, QFont.Bold))
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet('color:#1a5fb4;')
        layout.addWidget(self.result_label)

        row = QHBoxLayout()
        self.local_button = QPushButton('选择本地图片')
        self.open_button = QPushButton('打开摄像头')
        self.snapshot_button = QPushButton('拍照')
        self.close_button = QPushButton('关闭摄像头')
        self.save_button = QPushButton('保存画面')

        self.local_button.clicked.connect(self.choose_image)
        self.open_button.clicked.connect(self.open_camera)
        self.snapshot_button.clicked.connect(self.take_snapshot)
        self.close_button.clicked.connect(self.close_camera)
        self.save_button.clicked.connect(self.save_current)

        for button in (self.local_button, self.open_button, self.snapshot_button,
                       self.close_button, self.save_button):
            row.addWidget(button)
        layout.addLayout(row)

        self.predict_button = QPushButton('开始识别')
        self.predict_button.clicked.connect(self.predict_current)
        layout.addWidget(self.predict_button)

        hint = QLabel('四层 CNN 55.08% · AlexNet 79.05% · ResNet18 89.63% · ResNet50 90.50% · ResNet101 90.50%（同一测试集）')
        hint.setAlignment(Qt.AlignCenter)
        hint.setStyleSheet('color:#888888;')
        layout.addWidget(hint)

    def switch_model(self):
        index = self.model_select.currentIndex()
        if index < 0:
            return
        name, path = MODEL_CHOICES[index]
        self.model, self.class_names, self.arch, error = load_model(path)

        if self.model is None:
            self.status_label.setText(f'状态：{name} 加载失败')
            self.result_label.setText(f'识别结果：{error}')
            for button in (self.open_button, self.snapshot_button, self.predict_button):
                button.setEnabled(False)
        else:
            self.status_label.setText(f'状态：已加载 {name}')
            for button in (self.open_button, self.snapshot_button, self.predict_button):
                button.setEnabled(True)
            if self.current_image is not None:
                self.predict(self.current_image)

    # ---------- 本地图片 ----------
    def choose_image(self):
        self.close_camera()
        path, _ = QFileDialog.getOpenFileName(
            self, '选择文具图片', '',
            '图片文件 (*.jpg *.jpeg *.png *.bmp);;所有文件 (*.*)')
        if not path:
            return

        try:
            image = Image.open(path).convert('RGB')
        except Exception as e:
            QMessageBox.critical(self, '错误', f'图片读取失败：{e}')
            return

        self.current_image = image
        self.current_frame = None
        self.show_pil(image)
        self.status_label.setText(f'状态：已选择图片 {os.path.basename(path)}')
        self.predict(image)

    def show_pil(self, image):
        rgb = image.resize((780, 400))
        data = np.array(rgb)
        qimg = QImage(data.data, data.shape[1], data.shape[0], 3 * data.shape[1],
                      QImage.Format_RGB888).copy()
        self.preview.setPixmap(QPixmap.fromImage(qimg))

    # ---------- 摄像头 ----------
    def open_camera(self):
        if self.model is None:
            QMessageBox.warning(self, '提示', '模型未加载，无法识别')
            return
        if self.cap is not None:
            return

        cap, index = open_camera_device()
        if cap is None:
            QMessageBox.critical(
                self, '错误',
                '摄像头打开失败，请检查：\n'
                '1) Windows 设置 → 隐私 → 相机，允许桌面应用\n'
                '2) 是否被其它程序占用\n'
                '3) 笔记本可能有多个摄像头')
            return

        self.cap = cap
        self.frame_count = 0
        self.status_label.setText(f'状态：摄像头已打开（索引 {index}）')
        self.timer.start(30)

    def update_frame(self):
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            self.close_camera()
            QMessageBox.warning(self, '提示', '摄像头读取失败，已关闭')
            return

        self.current_frame = frame
        self.frame_count += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        self.show_pil(image)

        if self.frame_count % 10 == 0:
            self.predict(image)

    def take_snapshot(self):
        if self.current_frame is None:
            QMessageBox.warning(self, '提示', '请先打开摄像头')
            return
        image = Image.fromarray(cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB))
        self.current_image = image
        self.show_pil(image)
        self.status_label.setText('状态：已拍照')
        self.predict(image)

    def close_camera(self):
        self.timer.stop()
        cap = self.cap
        self.cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        self.current_frame = None
        # 刷新界面，避免看起来“没关掉”
        self.status_label.setText('状态：摄像头已关闭')
        self.preview.clear()
        self.preview.setText('未选择图片 / 未打开摄像头')

    def save_current(self):
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        if self.current_frame is not None:
            path = f'camera_{timestamp}.jpg'
            cv2.imwrite(path, self.current_frame)
        elif self.current_image is not None:
            path = f'image_{timestamp}.png'
            self.current_image.save(path)
        else:
            QMessageBox.warning(self, '提示', '当前没有可保存的画面')
            return
        QMessageBox.information(self, '保存成功', f'已保存为：{path}')

    # ---------- 预测 ----------
    def predict_current(self):
        if self.current_image is not None:
            self.predict(self.current_image)
        elif self.current_frame is not None:
            self.predict(Image.fromarray(cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)))
        else:
            QMessageBox.warning(self, '提示', '请先选择图片或打开摄像头')

    def predict(self, image):
        if self.model is None:
            return
        tensor = transform_for(self.arch)(image).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            prob = torch.softmax(self.model(tensor), dim=1)
            confidence, index = torch.max(prob, 1)
        name = self.class_names[index.item()]
        model_name = MODEL_CHOICES[self.model_select.currentIndex()][0]
        self.result_label.setText(
            f'识别结果：{name}    置信度：{confidence.item() * 100:.2f}%（{model_name}）')

    def closeEvent(self, event):
        self.close_camera()
        event.accept()


def main():
    app = QApplication([])
    try:
        from PyQt5.QtGui import QIcon
        app.setWindowIcon(QIcon(os.path.join('images', 'app_icon.png')))
    except Exception:
        pass
    app.setStyleSheet('''
        QWidget { font-family: "Microsoft YaHei"; font-size: 13px; color: #1e293b; }
        QWidget#central { background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                          stop:0 #f8faff, stop:0.5 #eef2ff, stop:1 #e0e7ff); }
        QLabel { color: #1e293b; }
        QPushButton { padding: 8px 18px; border-radius: 16px; border: none;
                      background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                  stop:0 #4f46e5, stop:1 #7c3aed);
                      color: white; font-weight: bold; }
        QPushButton:hover { background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                  stop:0 #4338ca, stop:1 #6d28d9); }
        QPushButton:disabled { background: #cbd5e1; color: #f1f5f9; }
        QLineEdit, QComboBox { padding: 7px; border: 1.5px solid #cbd5e1;
                               border-radius: 8px; background: white; }
        QLineEdit:focus, QComboBox:focus { border-color: #6366f1; }
        QComboBox QAbstractItemView { background: white; selection-background-color: #e0e7ff; }
    ''')

    login = LoginDialog()
    if login.exec_() != QDialog.Accepted:
        return

    window = MainWindow()
    window.show()
    window.raise_()
    window.activateWindow()
    app.exec_()


if __name__ == '__main__':
    main()
