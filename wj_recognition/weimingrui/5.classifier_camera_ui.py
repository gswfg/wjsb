# -*- coding: utf-8 -*-
"""
=============================================================================
⑤ 图形界面版分类器（支持摄像头）
=============================================================================
对应原水果项目 5.classifier_camera_ui.py。

在 ④ 的基础上增加：
    - 打开/关闭摄像头（cv2.VideoCapture）
    - 实时画面预览（子线程读帧 + 主线程刷新，队列传递）
    - 拍照预测（对当前帧分类）
本地图片预测功能保留。

关键设计（Windows 必知）：
    - Tkinter 只能在主线程操作控件/创建 PhotoImage；子线程只负责读帧入队。
    - 队列 maxsize=1，丢旧帧保实时；用 root.after 而非 sleep，不阻塞事件循环。
    - 摄像头 BGR 必须转 RGB，否则颜色错乱导致误判。
    - 关闭窗口必须 cap.release()，否则下次打不开。

运行：python 5.classifier_camera_ui.py
=============================================================================
"""

import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageTk

from model_loader import load_checkpoint

MODEL_PATH = "models/stationery_classification_model.pth"
IMG_SIZE = 128
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# =============================================================================
# 一、模型定义（与 3.train_cnn.py 完全一致）
# =============================================================================
class StationeryCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# =============================================================================
# 二、用户信息 / 模型加载
# =============================================================================
def load_user_info():
    users = {}
    if not os.path.exists("user_info.txt"):
        return {"admin": "123456"}
    with open("user_info.txt", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if ":" in line:
                u, p = line.split(":", 1)
            elif " / " in line:
                u, p = line.split(" / ", 1)
            elif " " in line:
                u, p = line.split(" ", 1)
            else:
                continue
            users[u.strip()] = p.strip()
    return users or {"admin": "123456"}


def load_model():
    fallback = ["钢笔", "笔记本", "橡皮", "尺子", "剪刀"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(MODEL_PATH):
        return None, device, fallback
    try:
        model, class_names, img_size, meta = load_checkpoint(MODEL_PATH, device)
        print(f"模型已加载：{meta['model_name']}，准确率 {meta['accuracy']*100:.2f}%")
        return model, device, class_names
    except Exception as e:
        print(f"模型加载失败：{e}")
        return None, device, fallback


TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


def predict_pil(model, pil_image, device, class_names):
    """对 PIL 图片（RGB）做预测。"""
    tensor = TRANSFORM(pil_image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        prob = torch.softmax(outputs, dim=1)
        confidence, idx = torch.max(prob, 1)
    return class_names[idx.item()], round(confidence.item() * 100, 2)


# =============================================================================
# 三、登录窗口
# =============================================================================
def show_login(users):
    login = tk.Tk()
    login.title("文具识别系统 - 登录")
    login.geometry("360x200")
    login.resizable(False, False)
    tk.Label(login, text="文具识别系统", font=("SimHei", 16, "bold")).pack(pady=12)
    frame = tk.Frame(login)
    frame.pack(pady=6)
    tk.Label(frame, text="用户名：").grid(row=0, column=0, padx=6, pady=6)
    tk.Label(frame, text="密码：").grid(row=1, column=0, padx=6, pady=6)
    user_var = tk.StringVar()
    pwd_var = tk.StringVar()
    tk.Entry(frame, textvariable=user_var, width=22).grid(row=0, column=1)
    tk.Entry(frame, textvariable=pwd_var, show="*", width=22).grid(row=1, column=1)
    result = {"ok": False}

    def do_login():
        u = user_var.get().strip().lower()
        p = pwd_var.get().strip()
        if any(name.lower() == u and pwd == p for name, pwd in users.items()):
            result["ok"] = True
            login.destroy()
        else:
            messagebox.showerror("登录失败", "用户名或密码错误！")

    tk.Button(login, text="登录", command=do_login, width=12).pack(pady=10)
    login.mainloop()
    return result["ok"]


# =============================================================================
# 四、摄像头工具函数
# =============================================================================
def open_camera(index=0, width=700, height=380, warmup_reads=5):
    """DSHOW 优先、MSMF 兜底打开摄像头；预热丢掉首帧未就绪的无效帧。"""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(warmup_reads):
            ret, _ = cap.read()
            if ret:
                return cap
            time.sleep(0.1)
        cap.release()
    return None


# =============================================================================
# 五、主界面
# =============================================================================
class CameraClassifierApp:
    def __init__(self, root, model, device, class_names):
        self.root = root
        self.model = model
        self.device = device
        self.class_names = class_names

        self.cap = None
        self.is_camera_open = False
        self.current_frame = None                   # 原始帧（BGR），用于拍照预测
        self.current_image = None                   # 本地图片（PIL）
        self.frame_queue = queue.Queue(maxsize=1)   # 主线程与读帧线程之间的缓冲

        root.title("文具识别系统 - 摄像头版")
        root.geometry("760x640")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        tk.Label(root, text="文具识别分类器（摄像头 + 本地图片）",
                 font=("SimHei", 16, "bold")).pack(pady=8)

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=6)
        tk.Button(btn_frame, text="打开摄像头", command=self.start_camera, width=14).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_frame, text="关闭摄像头", command=self.stop_camera, width=14).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_frame, text="拍照预测", command=self.predict_camera, width=14).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_frame, text="选择本地图片", command=self.select_image, width=14).pack(side=tk.LEFT, padx=4)

        display_frame = tk.Frame(root, width=700, height=380, relief=tk.GROOVE, bd=1)
        display_frame.pack(pady=6)
        display_frame.pack_propagate(False)
        self.display_label = tk.Label(display_frame, text="摄像头未打开", fg="gray")
        self.display_label.pack(expand=True)

        self.result_label = tk.Label(root, text="预测结果：—", font=("SimHei", 13),
                                     wraplength=700, justify=tk.CENTER)
        self.result_label.pack(pady=10)

    # ---------- 摄像头 ----------
    def start_camera(self):
        if self.is_camera_open:
            return
        cap = open_camera(0)
        if cap is None:
            messagebox.showerror("错误", "无法打开摄像头！请检查是否被占用或权限设置。")
            return
        self.cap = cap
        self.is_camera_open = True
        # 子线程只负责读帧入队，绝不碰任何 Tk 控件
        threading.Thread(target=self.camera_read_loop, daemon=True).start()
        self.update_camera_display()

    def camera_read_loop(self):
        while self.is_camera_open and self.cap:
            ret, frame = self.cap.read()
            if not ret:
                self.is_camera_open = False
                self.cap.release()
                self.cap = None
                self.root.after(0, self.reset_camera_ui)
                break
            self.current_frame = frame                  # 原图，供拍照预测
            display = cv2.resize(frame, (700, 380))
            try:
                self.frame_queue.put_nowait(display)
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()       # 丢旧帧，保实时
                except queue.Empty:
                    pass
                self.frame_queue.put_nowait(display)

    def update_camera_display(self):
        """主线程定时取帧并刷新（PhotoImage 必须在主线程创建）。"""
        if not self.is_camera_open:
            return
        try:
            frame = self.frame_queue.get_nowait()
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # ★ BGR -> RGB
            photo = ImageTk.PhotoImage(image=Image.fromarray(img_rgb))
            self.display_label.config(image=photo, text="")
            self.display_label.photo = photo                # 持有引用
        except queue.Empty:
            pass
        self.root.after(30, self.update_camera_display)      # ≈33 FPS

    def stop_camera(self):
        self.is_camera_open = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.reset_camera_ui()

    def reset_camera_ui(self):
        self.display_label.config(image="", text="摄像头未打开")

    def predict_camera(self):
        if self.model is None:
            messagebox.showwarning("提示", "模型未加载，无法预测！请先运行 3.train_cnn.py")
            return
        if not self.is_camera_open or self.current_frame is None:
            messagebox.showwarning("提示", "请先打开摄像头！")
            return
        try:
            img_rgb = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(img_rgb)
            pred, conf = predict_pil(self.model, pil, self.device, self.class_names)
            self.result_label.config(text=f"预测结果：{pred}\n置信度：{conf}%")
        except Exception as e:
            messagebox.showerror("错误", f"预测失败：{e}")

    # ---------- 本地图片 ----------
    def select_image(self):
        path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            image = Image.open(path).convert("RGB")
            self.current_image = image
            display = image.copy()
            display.thumbnail((700, 380))
            photo = ImageTk.PhotoImage(display)
            self.display_label.config(image=photo, text="")
            self.display_label.photo = photo
            if self.model is not None:
                pred, conf = predict_pil(self.model, image, self.device, self.class_names)
                self.result_label.config(text=f"预测结果：{pred}\n置信度：{conf}%")
        except Exception as e:
            messagebox.showerror("错误", f"无法打开图片：{e}")

    # ---------- 资源释放 ----------
    def on_close(self):
        self.is_camera_open = False
        if self.cap:
            self.cap.release()                          # ★ 释放摄像头
            self.cap = None
        self.root.destroy()


if __name__ == "__main__":
    users = load_user_info()
    if show_login(users):
        model, device, class_names = load_model()
        root = tk.Tk()
        app = CameraClassifierApp(root, model, device, class_names)
        root.mainloop()
