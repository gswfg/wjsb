# -*- coding: utf-8 -*-
"""
=============================================================================
⑦ 集成预测界面（教师 + 学生 + 集成，支持摄像头）
=============================================================================
对应原水果项目 7.distillation_predictor.py，功能最完整。

    - 自动加载教师与学生两个模型，并校验类别数/顺序一致；
    - 三种预测模式：单模型·教师 / 单模型·学生 / 集成模型（先平均 logits 再 softmax）；
    - 支持本地图片与摄像头（子线程读帧 + 主线程刷新，队列传递）；
    - 后台线程评估教师/学生/集成准确率，队列回传结果。

模型路径（在主函数里，换模型只改这两行）：
    TEACHER_MODEL_PATH = models/stationery_classification_model.pth
    STUDENT_MODEL_PATH = models/distilled_stationery_model.pth

运行：python 7.distillation_predictor.py
=============================================================================
"""

import os
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.datasets import DatasetFolder
from PIL import Image, ImageTk

from model_loader import load_checkpoint

IMG_SIZE = 128
BATCH_SIZE = 32
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
DATA_ROOT = "./stationery_images_split"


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


def load_single_model(path, device):
    """加载单个模型，返回 (model, class_names, num_classes)。"""
    if not os.path.exists(path):
        messagebox.showerror("错误", f"未找到模型文件：{path}\n请先运行对应训练脚本。")
        return None, [], 0
    try:
        model, class_names, img_size, meta = load_checkpoint(path, device)
        print(f"模型已加载：{os.path.basename(path)} -> {meta['model_name']}")
        return model, class_names, len(class_names)
    except Exception as e:
        messagebox.showerror("错误", f"加载模型失败：{path}\n{e}")
        return None, [], 0


def load_ensemble_models(teacher_path, student_path, device):
    """加载双模型并校验类别数/顺序一致，不一致则拒绝加载。"""
    teacher_model, teacher_classes, teacher_num = load_single_model(teacher_path, device)
    student_model, student_classes, student_num = load_single_model(student_path, device)

    if teacher_model and student_model:
        if teacher_num != student_num:
            messagebox.showerror("错误", f"类别数不一致！教师：{teacher_num} | 学生：{student_num}")
            return None, None, device, []
        if teacher_classes != student_classes:
            messagebox.showerror(
                "错误",
                f"类别顺序不一致！\n教师：{teacher_classes}\n学生：{student_classes}",
            )
            return None, None, device, []
        return teacher_model, student_model, device, teacher_classes
    return teacher_model, student_model, device, []


# =============================================================================
# 三、预测逻辑
# =============================================================================
TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


def to_pil(frame):
    """摄像头帧（numpy BGR）或本地图片（PIL）统一转成 RGB 的 PIL 图。"""
    if isinstance(frame, np.ndarray):
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return frame.convert("RGB")


def predict_with_model(model, image, device, class_names):
    """单模型预测，返回 (类别名, 置信度)。"""
    tensor = TRANSFORM(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        prob = torch.softmax(outputs, dim=1)
        confidence, idx = torch.max(prob, 1)
    return class_names[idx.item()], round(confidence.item() * 100, 2)


def predict_ensemble(teacher, student, image, device, class_names):
    """集成预测：先平均 logits，再 softmax（保留 logit 尺度信息）。"""
    tensor = TRANSFORM(image).unsqueeze(0).to(device)
    with torch.no_grad():
        teacher_logits = teacher(tensor)
        student_logits = student(tensor)
        ensemble_logits = (teacher_logits + student_logits) / 2.0
        prob = torch.softmax(ensemble_logits, dim=1)
        confidence, idx = torch.max(prob, 1)
    return class_names[idx.item()], round(confidence.item() * 100, 2)


# =============================================================================
# 四、登录窗口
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
# 五、摄像头工具
# =============================================================================
def open_camera(index=0, width=780, height=400, warmup_reads=5):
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
# 六、准确率评估（后台线程 + 队列回传）
# =============================================================================
def custom_image_loader(path):
    try:
        with open(path, "rb") as f:
            Image.open(f).verify()
        with open(path, "rb") as f:
            return Image.open(f).convert("RGB")
    except Exception:
        return None


class FilteredDataset(Dataset):
    def __init__(self, samples, targets, transform=None):
        self.samples, self.targets, self.transform = samples, targets, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, label = self.samples[index], self.targets[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def evaluate_ensemble_accuracy(teacher, student, device, result_queue):
    """在测试集上分别评估教师/学生/集成准确率，结果放入队列。"""
    try:
        test_dir = os.path.join(DATA_ROOT, "test")
        raw = DatasetFolder(test_dir, loader=custom_image_loader,
                            extensions=(".jpg", ".jpeg", ".png", ".bmp"))
        samples, targets = [], []
        for idx in range(len(raw)):
            sample, target = raw[idx]
            if sample is not None:
                samples.append(sample)
                targets.append(target)
        loader = DataLoader(FilteredDataset(samples, targets, TRANSFORM),
                            batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=True)

        t_correct = s_correct = e_correct = total = 0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                t_logits = teacher(images)
                s_logits = student(images)
                e_logits = (t_logits + s_logits) / 2.0
                _, t_preds = torch.max(t_logits, 1)
                _, s_preds = torch.max(s_logits, 1)
                _, e_preds = torch.max(e_logits, 1)
                t_correct += (t_preds == labels).sum().item()
                s_correct += (s_preds == labels).sum().item()
                e_correct += (e_preds == labels).sum().item()
                total += labels.size(0)
        result_queue.put((
            t_correct / total, s_correct / total, e_correct / total, total, "评估成功"
        ))
    except Exception as e:
        result_queue.put((0.0, 0.0, 0.0, 0, f"评估失败：{e}"))


# =============================================================================
# 七、主界面
# =============================================================================
class StationeryClassifierApp:
    def __init__(self, root, teacher, student, device, class_names):
        self.root = root
        self.teacher = teacher
        self.student = student
        self.device = device
        self.class_names = class_names

        self.cap = None
        self.is_camera_open = False
        self.current_frame = None
        self.current_image = None
        self.frame_queue = queue.Queue(maxsize=1)
        self.result_queue = queue.Queue()

        root.title("文具识别系统 - 集成预测")
        root.geometry("820x700")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        tk.Label(root, text="文具识别系统（教师 / 学生 / 集成）",
                 font=("SimHei", 16, "bold")).pack(pady=8)

        # 模式选择
        mode_frame = tk.LabelFrame(root, text="预测模式", padx=10, pady=6)
        mode_frame.pack(fill=tk.X, padx=20, pady=6)
        self.mode_var = tk.StringVar(value="ensemble")
        tk.Radiobutton(mode_frame, text="集成模型（教师+学生）", variable=self.mode_var,
                       value="ensemble").pack(side=tk.LEFT, padx=10)
        tk.Radiobutton(mode_frame, text="单模型 · 教师", variable=self.mode_var,
                       value="teacher").pack(side=tk.LEFT, padx=10)
        tk.Radiobutton(mode_frame, text="单模型 · 学生", variable=self.mode_var,
                       value="student").pack(side=tk.LEFT, padx=10)

        # 按钮
        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=6)
        tk.Button(btn_frame, text="打开摄像头", command=self.start_camera, width=14).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_frame, text="关闭摄像头", command=self.stop_camera, width=14).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_frame, text="选择本地图片", command=self.select_image, width=14).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_frame, text="执行预测", command=self.predict_button_click, width=14).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_frame, text="评估集成准确率", command=self.eval_ensemble_accuracy, width=16).pack(side=tk.LEFT, padx=4)

        display_frame = tk.Frame(root, width=780, height=400, relief=tk.GROOVE, bd=1)
        display_frame.pack(pady=6)
        display_frame.pack_propagate(False)
        self.display_label = tk.Label(display_frame, text="请选择图片或打开摄像头", fg="gray")
        self.display_label.pack(expand=True)

        self.result_label = tk.Label(root, text="预测结果：—", font=("SimHei", 14),
                                     wraplength=760, justify=tk.CENTER)
        self.result_label.pack(pady=10)

        self.progress = ttk.Progressbar(root, orient=tk.HORIZONTAL, length=400, mode="indeterminate")

    # ---------- 摄像头 ----------
    def start_camera(self):
        if self.is_camera_open:
            return
        cap = open_camera(0)
        if cap is None:
            messagebox.showerror("错误", "无法打开摄像头！")
            return
        self.cap = cap
        self.is_camera_open = True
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
            self.current_frame = frame
            display = cv2.resize(frame, (780, 400))
            try:
                self.frame_queue.put_nowait(display)
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
                self.frame_queue.put_nowait(display)

    def update_camera_display(self):
        if not self.is_camera_open:
            return
        try:
            frame = self.frame_queue.get_nowait()
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(image=Image.fromarray(img_rgb))
            self.display_label.config(image=photo, text="")
            self.display_label.photo = photo
        except queue.Empty:
            pass
        self.root.after(30, self.update_camera_display)

    def stop_camera(self):
        self.is_camera_open = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.reset_camera_ui()

    def reset_camera_ui(self):
        self.display_label.config(image="", text="请选择图片或打开摄像头")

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
            display.thumbnail((780, 400))
            photo = ImageTk.PhotoImage(display)
            self.display_label.config(image=photo, text="")
            self.display_label.photo = photo
            self.result_label.config(text="预测结果：—（点击「执行预测」）")
        except Exception as e:
            messagebox.showerror("错误", f"无法打开图片：{e}")

    # ---------- 统一预测入口 ----------
    def predict_button_click(self):
        """一个按钮服务两种数据源：优先摄像头当前帧，其次本地图片。"""
        if self.teacher is None or self.student is None:
            messagebox.showwarning("提示", "模型未加载，无法预测！")
            return
        if self.is_camera_open and self.current_frame is not None:
            self._predict_with_frame(self.current_frame)
        elif self.current_image is not None:
            self._predict_with_frame(self.current_image)
        else:
            messagebox.showwarning("提示", "请先选择本地图片或打开摄像头！")

    def _predict_with_frame(self, frame):
        image = to_pil(frame)
        mode = self.mode_var.get()
        try:
            if mode == "teacher":
                pred, conf = predict_with_model(self.teacher, image, self.device, self.class_names)
                mode_text = "教师模型"
            elif mode == "student":
                pred, conf = predict_with_model(self.student, image, self.device, self.class_names)
                mode_text = "学生模型"
            else:
                pred, conf = predict_ensemble(self.teacher, self.student, image,
                                              self.device, self.class_names)
                mode_text = "集成模型"
            self.result_label.config(
                text=f"[{mode_text}] 预测结果：{pred}\n置信度：{conf}%"
            )
        except Exception as e:
            messagebox.showerror("错误", f"预测失败：{e}")

    # ---------- 集成准确率评估 ----------
    def eval_ensemble_accuracy(self):
        if self.teacher is None or self.student is None:
            messagebox.showwarning("提示", "模型未加载，无法评估！")
            return
        self.progress.pack(pady=4)
        self.progress.start(10)
        threading.Thread(
            target=evaluate_ensemble_accuracy,
            args=(self.teacher, self.student, self.device, self.result_queue),
            daemon=True,
        ).start()
        self.root.after(100, self.poll_eval_result)

    def poll_eval_result(self):
        """主线程轮询队列取结果，避免在子线程直接弹窗。"""
        try:
            t_acc, s_acc, e_acc, total, msg = self.result_queue.get_nowait()
            self.progress.stop()
            self.progress.pack_forget()
            messagebox.showinfo(
                "集成准确率评估",
                f"{msg}\n测试集样本数：{total}\n\n"
                f"教师模型准确率：{t_acc*100:.2f}%\n"
                f"学生模型准确率：{s_acc*100:.2f}%\n"
                f"集成模型准确率：{e_acc*100:.2f}%",
            )
        except queue.Empty:
            self.root.after(100, self.poll_eval_result)

    def on_close(self):
        self.is_camera_open = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.root.destroy()


# =============================================================================
# 八、主函数
# =============================================================================
if __name__ == "__main__":
    TEACHER_MODEL_PATH = "models/stationery_classification_model.pth"
    STUDENT_MODEL_PATH = "models/distilled_stationery_model.pth"

    users = load_user_info()
    if show_login(users):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        teacher, student, device, class_names = load_ensemble_models(
            TEACHER_MODEL_PATH, STUDENT_MODEL_PATH, device
        )
        if class_names:
            print(f"已加载双模型，类别（{len(class_names)} 类）：{class_names}")
        root = tk.Tk()
        app = StationeryClassifierApp(root, teacher, student, device, class_names)
        root.mainloop()
