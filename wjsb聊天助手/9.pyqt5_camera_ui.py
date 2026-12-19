# -*- coding: utf-8 -*-
"""
=============================================================================
⑨ PyQt5 摄像头界面 —— 带模型下拉框（ResNet18 / AlexNet / ResNet50 可切换）
=============================================================================
界面风格参考同学版本：大预览区 + 状态 + 识别结果 + 模型下拉框 +
    选择本地图片 / 打开摄像头 / 关闭摄像头 / 拍照 / 保存当前画面

与本项目的差异（已适配）：
    - 类别为本项目 5 类（钢笔/笔记本/橡皮/尺子/剪刀），非同学的 6 类
    - 模型下拉框列出本地全部可用权重，切换时懒加载并缓存
    - 统一走 model_loader.load_checkpoint，按各自 img_size 预处理

运行：
    python 9.pyqt5_camera_ui.py
=============================================================================
"""

import os
import sys

# ---------------------------------------------------------------------------
# 修复：中文用户名环境下 Qt 内部把插件路径里的中文变成 ???，导致
# "no Qt platform plugin could be initialized"。必须在 import Qt 之前，
# 显式把 QT_QPA_PLATFORM_PLUGIN_PATH 指向真实的 platforms 目录。
# ---------------------------------------------------------------------------
try:
    import PyQt5 as _pyqt5
    _plugin_dir = os.path.join(os.path.dirname(_pyqt5.__file__),
                               "Qt5", "plugins", "platforms")
    if os.path.isfile(os.path.join(_plugin_dir, "qwindows.dll")):
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = _plugin_dir
except Exception:
    pass

import cv2
import torch
import numpy as np
from PIL import Image

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QComboBox,
    QFileDialog, QMessageBox, QVBoxLayout, QHBoxLayout, QFrame,
)

from model_loader import load_checkpoint, build_preprocess

# ---------------------- 模型清单（下拉框选项） ----------------------
# (下拉框文字, 权重路径)
MODEL_LIST = [
    ("ResNet18（84.35%）",        "models/compare/resnet18_best.pth"),
    ("ResNet50 微调（86.09%）",   "models/compare/resnet50_finetune_best.pth"),
    ("AlexNet（73.04%）",         "models/compare/alexnet_best.pth"),
    ("ResNet50 从零（42.61%）",    "models/compare/resnet50_scratch_best.pth"),
    ("自研 CNN（51.30%）",         "models/compare/stationery_cnn_best.pth"),
]
DEFAULT_MODEL_INDEX = 0           # 默认 ResNet18（老师指定）


class ClassifierWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("文具图像分类器（摄像头版）")
        self.resize(1024, 820)

        # 模型相关状态
        self.model = None
        self.class_names = []
        self.img_size = 128
        self.preprocess = None
        self.meta = {}
        self.cache = {}                       # 路径 -> (model, names, size, preprocess, meta)
        self.current_index = -1

        # 图像 / 摄像头状态
        self.current_pil = None               # 当前显示的 PIL 图像（用于保存/预测）
        self.cap = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._read_camera_frame)

        self._build_ui()
        self._switch_model(DEFAULT_MODEL_INDEX)

    # ---------------------- 界面搭建 ----------------------
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 12, 24, 20)
        root.setSpacing(10)

        # 标题
        title = QLabel("文具图像分类器")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("SimHei", 26, QFont.Bold))
        root.addWidget(title)

        # 预览区（带边框）
        self.preview = QLabel("选择本地图片或打开摄像头")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(480)
        self.preview.setStyleSheet(
            "QLabel { border: 2px solid #888; background: #f5f5f5; color: #888;"
            " font-size: 15px; }"
        )
        self.preview.setScaledContents(False)
        root.addWidget(self.preview, stretch=1)

        # 状态
        self.status_label = QLabel("状态：等待操作")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setFont(QFont("SimHei", 11))
        root.addWidget(self.status_label)

        # 识别结果
        self.result_label = QLabel("识别结果：—")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setFont(QFont("SimHei", 16, QFont.Bold))
        self.result_label.setStyleSheet("color: #1a5fb4;")
        root.addWidget(self.result_label)

        # 模型下拉框
        model_row = QHBoxLayout()
        model_row.addStretch(1)
        model_row.addWidget(QLabel("模型："))
        self.combo = QComboBox()
        self.combo.setMinimumWidth(240)
        for text, _ in MODEL_LIST:
            self.combo.addItem(text)
        self.combo.setCurrentIndex(DEFAULT_MODEL_INDEX)
        self.combo.currentIndexChanged.connect(self._switch_model)
        model_row.addWidget(self.combo)
        model_row.addStretch(1)
        root.addLayout(model_row)

        # 按钮行
        btn_row = QHBoxLayout()
        self.btn_select = QPushButton("选择本地图片")
        self.btn_open = QPushButton("打开摄像头")
        self.btn_close = QPushButton("关闭摄像头")
        self.btn_shot = QPushButton("拍照")
        self.btn_save = QPushButton("保存当前画面")
        for b in (self.btn_select, self.btn_open, self.btn_close,
                  self.btn_shot, self.btn_save):
            b.setMinimumHeight(34)
            btn_row.addWidget(b)
        root.addLayout(btn_row)

        self.btn_select.clicked.connect(self.select_image)
        self.btn_open.clicked.connect(self.open_camera)
        self.btn_close.clicked.connect(self.close_camera)
        self.btn_shot.clicked.connect(self.predict_camera)
        self.btn_save.clicked.connect(self.save_current)

    # ---------------------- 模型加载 / 切换 ----------------------
    def _switch_model(self, index):
        if index < 0 or index >= len(MODEL_LIST):
            return
        label, path = MODEL_LIST[index]
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if path in self.cache:
                (self.model, self.class_names, self.img_size,
                 self.preprocess, self.meta) = self.cache[path]
            else:
                if not os.path.exists(path):
                    raise FileNotFoundError(f"找不到权重文件：\n{path}")
                model, names, size, meta = load_checkpoint(path)
                preprocess = build_preprocess(size)
                self.cache[path] = (model, names, size, preprocess, meta)
                self.model, self.class_names, self.img_size = model, names, size
                self.preprocess, self.meta = preprocess, meta
            self.current_index = index
            acc = self.meta.get("accuracy", 0.0) * 100
            self.status_label.setText(
                f"状态：已加载 {label}  |  {self.img_size}×{self.img_size}  |  准确率 {acc:.2f}%")
            # 若当前已有图片，立即用新模型重新预测
            if self.current_pil is not None:
                self._predict_pil(self.current_pil, prefix="切换模型后 ")
        except Exception as e:
            QMessageBox.critical(self, "模型加载失败", str(e))
        finally:
            QApplication.restoreOverrideCursor()

    # ---------------------- 显示 / 预测 ----------------------
    def _show_pil(self, pil):
        """把 PIL 图像按比例显示在预览区，并保存当前图像。"""
        self.current_pil = pil.copy()
        w = self.preview.width() - 12
        h = self.preview.height() - 12
        scaled = pil.copy()
        scaled.thumbnail((w, h), Image.LANCZOS)
        if scaled.mode == "RGB":
            qimg = QImage(scaled.tobytes(), scaled.width, scaled.height,
                          scaled.width * 3, QImage.Format_RGB888)
        else:
            scaled = scaled.convert("RGB")
            qimg = QImage(scaled.tobytes(), scaled.width, scaled.height,
                          scaled.width * 3, QImage.Format_RGB888)
        self.preview.setPixmap(QPixmap.fromImage(qimg))

    def _predict_pil(self, pil, prefix=""):
        if self.model is None:
            return
        try:
            tensor = self.preprocess(pil).unsqueeze(0)
            with torch.no_grad():
                out = self.model(tensor)
                probs = torch.softmax(out, dim=1)
                conf, idx = torch.max(probs, 1)
                name = self.class_names[int(idx.item())]
                c = conf.item() * 100
            label = MODEL_LIST[self.current_index][0].split("（")[0]
            self.result_label.setText(
                f"{prefix}识别结果：{name}    置信度：{c:.2f}%（{label}）")
        except Exception as e:
            self.result_label.setText(f"识别失败：{e}")

    # ---------------------- 功能按钮 ----------------------
    def select_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp)")
        if not path:
            return
        try:
            pil = Image.open(path).convert("RGB")   # PIL 支持中文路径
            self._show_pil(pil)
            self.status_label.setText(f"状态：已选择本地图片  {os.path.basename(path)}")
            self._predict_pil(pil)
        except Exception as e:
            QMessageBox.critical(self, "打开图片失败", str(e))

    def open_camera(self):
        if self.cap is not None and self.cap.isOpened():
            QMessageBox.information(self, "提示", "摄像头已打开")
            return
        # DSHOW 优先，MSMF 兜底
        for backend, name in [(cv2.CAP_DSHOW, "DSHOW"), (cv2.CAP_MSMF, "MSMF")]:
            cap = cv2.VideoCapture(0, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.cap = cap
                self.timer.start(30)            # ~33 FPS
                self.status_label.setText(f"状态：摄像头已打开（{name}）")
                return
            cap.release()
        QMessageBox.critical(self, "错误", "无法打开摄像头！请检查是否被占用或权限设置。")

    def close_camera(self):
        if self.cap is not None:
            self.timer.stop()
            self.cap.release()
            self.cap = None
            self.status_label.setText("状态：摄像头已关闭")

    def _read_camera_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return
        ret, frame = self.cap.read()
        if not ret:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        self._show_pil(pil)
        self.status_label.setText("状态：摄像头预览中（点“拍照”进行识别）")

    def predict_camera(self):
        if self.cap is None or not self.cap.isOpened():
            QMessageBox.warning(self, "提示", "请先打开摄像头！")
            return
        if self.current_pil is None:
            QMessageBox.warning(self, "提示", "尚未读到摄像头画面！")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self._predict_pil(self.current_pil)
        QApplication.restoreOverrideCursor()

    def save_current(self):
        if self.current_pil is None:
            QMessageBox.warning(self, "提示", "当前没有画面可保存！")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存画面", "capture.png", "PNG 图片 (*.png);;JPG 图片 (*.jpg)")
        if not path:
            return
        try:
            self.current_pil.save(path)
            QMessageBox.information(self, "已保存", f"画面已保存到：\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "保存失败", str(e))

    def closeEvent(self, event):
        self.close_camera()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    win = ClassifierWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
