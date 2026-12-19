# -*- coding: utf-8 -*-
"""
=============================================================================
④ 图形界面版分类器（本地图片）
=============================================================================
对应原水果项目 4.classifier_ui.py。

启动 -> 登录窗口 -> 主界面 -> 选图 -> 预测 -> 显示类别与置信度。
模型默认从 models/stationery_classification_model.pth 读取（教师模型）。

登录账号见 user_info.txt（默认 admin/123456、user/123456）。

运行：python 4.classifier_ui.py
=============================================================================
"""

import os
import tkinter as tk
from tkinter import filedialog, messagebox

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
# 一、模型定义（与 3.train_cnn.py 完全一致，单文件独立运行）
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
# 二、用户信息读取（自动统一为 用户名:密码 格式）
# =============================================================================
def load_user_info():
    """从 user_info.txt 读取账号，支持 ':'、' / '、空格三种分隔符。"""
    users = {}
    if not os.path.exists("user_info.txt"):
        return {"admin": "123456"}                  # 兜底账号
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
                continue                            # 无分隔符的行跳过
            users[u.strip()] = p.strip()
    return users or {"admin": "123456"}


# =============================================================================
# 三、模型加载（容错：模型缺失界面仍可运行）
# =============================================================================
def load_model():
    """加载模型与类别名；失败则返回 (None, cpu, 兜底类别)，界面不崩溃。"""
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


def predict_image(model, image_path, device, class_names):
    """单张本地图片预测，返回 (类别名, 置信度百分比)。"""
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        prob = torch.softmax(outputs, dim=1)
        confidence, idx = torch.max(prob, 1)
    return class_names[idx.item()], round(confidence.item() * 100, 2)


# =============================================================================
# 四、登录窗口
# =============================================================================
def show_login(users):
    """显示登录窗口，登录成功返回 True。"""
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
        # 用户名忽略大小写，密码区分大小写并去首尾空格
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
# 五、主界面
# =============================================================================
class ClassifierApp:
    def __init__(self, root, model, device, class_names):
        self.root = root
        self.model = model
        self.device = device
        self.class_names = class_names
        self.current_image = None                   # 当前显示的 PIL 图片

        root.title("文具识别系统 - 图片分类")
        root.geometry("600x520")

        tk.Label(root, text="文具识别分类器（本地图片）",
                 font=("SimHei", 16, "bold")).pack(pady=10)

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=6)
        self.select_btn = tk.Button(btn_frame, text="选择文具图片", command=self.select_image, width=16)
        self.select_btn.pack(side=tk.LEFT, padx=6)
        self.predict_btn = tk.Button(btn_frame, text="开始预测", command=self.predict,
                                     width=16, state=tk.DISABLED)
        self.predict_btn.pack(side=tk.LEFT, padx=6)

        # 固定图片显示区域，避免大图把结果区挤出窗口
        self.image_frame = tk.Frame(root, width=520, height=300, relief=tk.GROOVE, bd=1)
        self.image_frame.pack(pady=8, padx=40)
        self.image_frame.pack_propagate(False)
        self.image_label = tk.Label(self.image_frame, text="请先选择一张图片", fg="gray")
        self.image_label.pack(expand=True)

        self.result_label = tk.Label(root, text="预测结果：—", font=("SimHei", 13),
                                     wraplength=520, justify=tk.CENTER)
        self.result_label.pack(pady=12)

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
            self.current_path = path
            # 等比缩放到显示区域
            display = image.copy()
            display.thumbnail((500, 280))
            photo = ImageTk.PhotoImage(display)
            self.image_label.config(image=photo, text="")
            self.image_label.photo = photo          # ★ 必须持有引用，否则空白
            self.predict_btn.config(state=tk.NORMAL)
            self.result_label.config(text="预测结果：—")
        except Exception as e:
            messagebox.showerror("错误", f"无法打开图片：{e}")

    def predict(self):
        if self.model is None:
            messagebox.showwarning("提示", "模型未加载，无法预测！请先运行 3.train_cnn.py")
            return
        if self.current_image is None:
            return
        try:
            pred_name, confidence = predict_image(
                self.model, self.current_path, self.device, self.class_names
            )
            self.result_label.config(
                text=f"预测结果：{pred_name}\n置信度：{confidence}%"
            )
        except Exception as e:
            messagebox.showerror("错误", f"预测失败：{e}")


if __name__ == "__main__":
    users = load_user_info()
    if show_login(users):
        model, device, class_names = load_model()
        root = tk.Tk()
        app = ClassifierApp(root, model, device, class_names)
        root.mainloop()
