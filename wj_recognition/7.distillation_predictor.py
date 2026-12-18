import os

# 保证从任意目录启动都能找到数据与模型
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import queue
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models, datasets
from torch.utils.data import DataLoader
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

USER_INFO_PATH = 'user_info.txt'
FALLBACK_CLASSES = ['尺子', '本子', '杯子', '橡皮', '笔', '订书机']

# 两套模型：四层 CNN（教师/学生）与 ResNet18
MODEL_FILES = {
    'cnn': ('四层 CNN（教师）', 'models/stationery_classification_model.pth'),
    'student': ('四层 CNN（学生）', 'models/distilled_stationery_model.pth'),
    'resnet': ('ResNet18（教师）', 'models/resnet18_stationery_model.pth'),
    'resnet_student': ('ResNet18（学生）', 'models/distilled_resnet18_model.pth'),
    'alexnet': ('AlexNet（教师）', 'models/alexnet_stationery_model.pth'),
    'alexnet_student': ('AlexNet（学生）', 'models/distilled_alexnet_model.pth'),
    'resnet50': ('ResNet50（微调）', 'models/resnet50_stationery_model.pth'),
    'resnet50_scratch': ('ResNet50（从零）', 'models/resnet50_scratch_stationery_model.pth'),
    'resnet101': ('ResNet101（微调）', 'models/resnet101_stationery_model.pth'),
}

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

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CNN_TRANSFORM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

RESNET_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# ==================== 模型结构 ====================
class StationeryCNN(nn.Module):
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


class StationeryResNet(nn.Module):
    def __init__(self, num_classes=6):
        super(StationeryResNet, self).__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class StationeryResNet50(nn.Module):
    """ResNet50（与 3.train_resnet50_*.py 一致）"""

    def __init__(self, num_classes=6):
        super(StationeryResNet50, self).__init__()
        self.backbone = models.resnet50(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class StationeryResNet101(nn.Module):
    """ResNet101（微调，与 3.train_resnet101.py 一致）"""

    def __init__(self, num_classes=6):
        super(StationeryResNet101, self).__init__()
        self.backbone = models.resnet101(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class StationeryAlexNet(nn.Module):
    """AlexNet（与 3.train_alexnet.py 一致）"""

    def __init__(self, num_classes=6):
        super(StationeryAlexNet, self).__init__()
        self.backbone = models.alexnet(weights=None)
        self.backbone.classifier[6] = nn.Linear(
            self.backbone.classifier[6].in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


def build_model(arch, num_classes):
    if arch == 'resnet18':
        return StationeryResNet(num_classes)
    if arch == 'alexnet':
        return StationeryAlexNet(num_classes)
    if arch in ('resnet50', 'resnet50_scratch'):
        return StationeryResNet50(num_classes)
    if arch == 'resnet101':
        return StationeryResNet101(num_classes)
    return StationeryCNN(num_classes)


def transform_for(arch):
    return CNN_TRANSFORM if arch == 'cnn' else RESNET_TRANSFORM


# ==================== 工具函数 ====================
def load_user_info(path=USER_INFO_PATH):
    users = {}
    if not os.path.exists(path):
        print(f'未找到账号文件：{path}，使用默认账号 admin/123456')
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

    if not users:
        users['admin'] = '123456'
    return users


def load_single_model(model_path, device=DEVICE):
    """返回 (模型, 类别列表, arch)；失败返回 (None, [], None)"""
    if not os.path.exists(model_path):
        return None, [], None

    try:
        checkpoint = torch.load(model_path, map_location=device)
        class_names = checkpoint.get('class_names', FALLBACK_CLASSES)
        arch = checkpoint.get('arch', 'cnn')
        model = build_model(arch, len(class_names))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        return model, class_names, arch
    except Exception as e:
        print(f'模型加载失败：{model_path}（{e}）')
        return None, [], None


def load_all_models(device=DEVICE):
    models_dict = {}
    class_names = None

    for key, (label, path) in MODEL_FILES.items():
        model, classes, arch = load_single_model(path, device)
        if model is None:
            continue
        if class_names is None:
            class_names = classes
        elif class_names != classes:
            print(f'[警告] {label} 的类别顺序与其它模型不一致，已跳过')
            continue
        models_dict[key] = {'model': model, 'arch': arch, 'label': label}

    return models_dict, class_names or FALLBACK_CLASSES


def to_pil_image(frame):
    if isinstance(frame, np.ndarray):
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return frame.convert('RGB')


def model_logits(entry, image, device):
    tensor = transform_for(entry['arch'])(image).unsqueeze(0).to(device)
    with torch.no_grad():
        return entry['model'](tensor)


def predict_by_mode(frame, mode, models_dict, class_names, device=DEVICE):
    """按模式预测，返回 (类别, 置信度)"""
    image = to_pil_image(frame)

    with torch.no_grad():
        if mode == 'ensemble':
            weights = {'cnn': 0.0, 'student': 0.0, 'resnet': 0.2, 'resnet_student': 0.1,
                  'alexnet': 0.0, 'alexnet_student': 0.1, 'resnet50': 0.3,
                  'resnet50_scratch': 0.0}
            available = {k: weights.get(k, 0) for k in models_dict}
            weight_sum = sum(available.values()) or 1.0
            total = None
            for key, entry in models_dict.items():
                if available[key] == 0:
                    continue
                out = model_logits(entry, image, device) * (available[key] / weight_sum)
                total = out if total is None else total + out
            logits = total
        else:
            entry = models_dict.get(mode)
            if entry is None:
                return None, 0.0
            logits = model_logits(entry, image, device)

        prob = torch.softmax(logits, dim=1)
        confidence, pred_idx = torch.max(prob, 1)

    return class_names[pred_idx.item()], round(confidence.item() * 100, 2)


def evaluate_all(models_dict, class_names, data_dir='./stationery_images_split'):
    """在测试集上评估每种模式的准确率（每套模型用各自的输入尺寸）"""
    result = {}
    test_dir = os.path.join(data_dir, 'test')
    if not os.path.isdir(test_dir):
        return result

    image_folder = datasets.ImageFolder(test_dir)
    raw_samples = []
    for path, label in image_folder.samples:
        try:
            raw_samples.append((Image.open(path).convert('RGB'), label))
        except Exception:
            continue

    if not raw_samples:
        return result

    # 每种结构先各自预处理好张量，避免尺寸混用
    tensors = {}
    for entry in models_dict.values():
        arch = entry['arch']
        if arch in tensors:
            continue
        transform = transform_for(arch)
        tensors[arch] = torch.stack([transform(img) for img, _ in raw_samples])

    labels = torch.tensor([label for _, label in raw_samples])

    modes = list(models_dict.keys())
    if len(models_dict) >= 2:
        modes.append('ensemble')

    for mode in modes:
        logits = None
        with torch.no_grad():
            if mode == 'ensemble':
                weights = {'cnn': 0.0, 'student': 0.0, 'resnet': 0.2, 'resnet_student': 0.1,
                  'alexnet': 0.0, 'alexnet_student': 0.1, 'resnet50': 0.3,
                  'resnet50_scratch': 0.0}
                available = {k: weights.get(k, 0) for k in models_dict}
                weight_sum = sum(available.values()) or 1.0
                for key, entry in models_dict.items():
                    if available[key] == 0:
                        continue
                    out = entry['model'](tensors[entry['arch']].to(DEVICE))
                    weighted = out * (available[key] / weight_sum)
                    logits = weighted if logits is None else logits + weighted
            else:
                entry = models_dict[mode]
                logits = entry['model'](tensors[entry['arch']].to(DEVICE))

            _, pred = torch.max(logits, 1)
            correct = (pred.cpu() == labels).sum().item()
            total = labels.size(0)

        result[mode] = correct / total if total else 0.0

    return result


def open_camera_device():
    """依次尝试索引 0~2 与 DSHOW/MSMF 后端，返回 (cap, index)"""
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


# ==================== 登录窗口 ====================


# ---------- 界面主题（与网页版风格一致） ----------
UI_BG = '#f4f6fb'
UI_PRIMARY = '#4f46e5'
UI_PRIMARY_DARK = '#4338ca'
UI_TEXT = '#0f172a'
UI_MUTED = '#64748b'


def apply_theme(root):
    from tkinter import ttk
    root.configure(bg=UI_BG)
    try:
        root.iconbitmap('images/app_icon.ico')
    except Exception:
        pass
    try:
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TCombobox', padding=6, fieldbackground='white')
        style.configure('TProgressbar', background=UI_PRIMARY)
    except Exception:
        pass

    def hover_in(event, button):
        try:
            if str(button['state']) != 'disabled':
                button.configure(bg=UI_PRIMARY_DARK)
        except Exception:
            pass

    def hover_out(event, button):
        try:
            if str(button['state']) != 'disabled':
                button.configure(bg=UI_PRIMARY)
        except Exception:
            pass

    def walk(widget):
        for child in widget.winfo_children():
            cls = child.winfo_class()
            try:
                if cls == 'Button':
                    child.configure(bg=UI_PRIMARY, fg='white',
                                    activebackground=UI_PRIMARY_DARK,
                                    activeforeground='white',
                                    disabledforeground='#c7d2fe',
                                    relief='flat', bd=0, highlightthickness=0,
                                    cursor='hand2', padx=10, pady=5)
                    child.bind('<Enter>', lambda e, b=child: hover_in(e, b))
                    child.bind('<Leave>', lambda e, b=child: hover_out(e, b))
                elif cls == 'Label':
                    child.configure(bg=UI_BG)
                    font = str(child.cget('font'))
                    if '16' in font or '18' in font:
                        child.configure(fg=UI_PRIMARY_DARK)
                elif cls == 'Frame':
                    child.configure(bg=UI_BG)
            except Exception:
                pass
            walk(child)

    walk(root)


class LoginWindow:
    def __init__(self, root):
        self.root = root
        self.root.title('文具识别系统 - 登录')
        self.root.geometry('360x220')
        try:
            self.root.iconbitmap('images/app_icon.ico')
        except Exception:
            pass
        self.root.resizable(False, False)

        self.users = load_user_info()

        tk.Label(root, text='文具图像分类系统', font=('SimHei', 16, 'bold')).pack(pady=12)

        frame = tk.Frame(root)
        frame.pack(pady=4)

        tk.Label(frame, text='用户名：', font=('SimHei', 11)).grid(row=0, column=0, pady=5)
        self.username_entry = tk.Entry(frame, width=20)
        self.username_entry.grid(row=0, column=1, pady=5)
        self.username_entry.insert(0, 'admin')

        tk.Label(frame, text='密  码：', font=('SimHei', 11)).grid(row=1, column=0, pady=5)
        self.password_entry = tk.Entry(frame, width=20, show='*')
        self.password_entry.grid(row=1, column=1, pady=5)
        self.password_entry.insert(0, '123456')

        tk.Button(root, text='登 录', width=14, command=self.login).pack(pady=12)
        self.password_entry.bind('<Return>', lambda event: self.login())

    def login(self):
        username = self.username_entry.get().strip().lower()
        password = self.password_entry.get().strip()

        if username == '' or password == '':
            messagebox.showwarning('提示', '用户名和密码不能为空！')
            return

        if username in self.users and self.users[username] == password:
            for widget in self.root.winfo_children():
                widget.destroy()
            try:
                DistillationPredictorApp(self.root)
                self.root.lift()
            except Exception as e:
                messagebox.showerror('错误', f'主界面启动失败：{e}')
        else:
            messagebox.showerror('登录失败', '用户名或密码错误！')


# ==================== 主界面 ====================
class DistillationPredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title('文具识别（CNN + ResNet18）')
        self.root.geometry('840x800')

        self.models_dict, self.class_names = load_all_models()
        self.device = DEVICE

        self.cap = None
        self.is_camera_open = False
        self.current_frame = None
        self.current_image = None
        self.frame_queue = queue.Queue(maxsize=1)

        self.build_ui()
        apply_theme(self.root)

        if not self.models_dict:
            self.predict_button.config(state=tk.DISABLED)
            self.result_label.config(text='识别结果：模型未加载')

    def build_ui(self):
        tk.Label(self.root, text='文具识别系统', font=('SimHei', 18, 'bold')).pack(pady=8)
        tk.Label(self.root,
                 text='模型：' + '、'.join(entry['label'] for entry in self.models_dict.values()),
                 font=('SimHei', 9), fg='#666666').pack()

        self.display_frame = tk.Frame(self.root, width=760, height=380, bg='#f0f0f0',
                                      relief=tk.SUNKEN, borderwidth=2)
        self.display_frame.pack(pady=6)
        self.display_frame.pack_propagate(False)

        self.display_label = tk.Label(self.display_frame, text='未选择图片 / 未打开摄像头',
                                      bg='#f0f0f0', font=('SimHei', 12))
        self.display_label.pack(expand=True)

        self.status_label = tk.Label(self.root, text='状态：未选择图片 / 未打开摄像头',
                                     font=('SimHei', 10), fg='#555555')
        self.status_label.pack(pady=2)

        control_frame = tk.Frame(self.root)
        control_frame.pack(pady=6)

        self.local_button = tk.Button(control_frame, text='选择本地图片', width=13,
                                      command=self.choose_image)
        self.local_button.grid(row=0, column=0, padx=5)

        self.camera_button = tk.Button(control_frame, text='打开摄像头', width=13,
                                       command=self.open_camera)
        self.camera_button.grid(row=0, column=1, padx=5)

        self.close_camera_button = tk.Button(control_frame, text='关闭摄像头', width=13,
                                             command=self.close_camera)
        self.close_camera_button.grid(row=0, column=2, padx=5)

        self.snapshot_button = tk.Button(control_frame, text='拍照', width=13,
                                         command=self.take_snapshot)
        self.snapshot_button.grid(row=0, column=3, padx=5)

        self.save_button = tk.Button(control_frame, text='保存当前画面', width=13,
                                     command=self.save_current)
        self.save_button.grid(row=0, column=4, padx=5)

        mode_frame = tk.Frame(self.root)
        mode_frame.pack(pady=4)

        tk.Label(mode_frame, text='预测模式：', font=('SimHei', 11)).grid(row=0, column=0)
        self.mode_var = tk.StringVar(value=MODE_LABELS['cnn'])
        self.mode_box = ttk.Combobox(mode_frame, textvariable=self.mode_var, width=18,
                                     state='readonly', values=list(MODE_LABELS.values()))
        self.mode_box.grid(row=0, column=1, padx=6)

        self.predict_button = tk.Button(self.root, text='执行预测', width=16,
                                        command=self.predict_button_click)
        self.predict_button.pack(pady=6)

        self.eval_button = tk.Button(self.root, text='评估各模式准确率', width=16,
                                     command=self.eval_models)
        self.eval_button.pack(pady=2)

        self.progress = ttk.Progressbar(self.root, mode='indeterminate', length=320)
        self.progress.pack(pady=4)

        self.result_label = tk.Label(self.root, text='识别结果：无', font=('SimHei', 15, 'bold'),
                                     fg='#1a5fb4', wraplength=720, justify=tk.CENTER)
        self.result_label.pack(pady=8)

        self.root.protocol('WM_DELETE_WINDOW', self.on_close)

    def mode_key(self):
        label = self.mode_var.get()
        for key, value in MODE_LABELS.items():
            if value == label:
                return key
        return 'cnn'

    # ---------- 本地图片 ----------
    def choose_image(self):
        file_path = filedialog.askopenfilename(
            title='选择文具图片',
            filetypes=[('图片文件', '*.jpg *.jpeg *.png *.bmp'), ('所有文件', '*.*')]
        )
        if not file_path:
            return

        try:
            image = Image.open(file_path).convert('RGB')
        except Exception as e:
            messagebox.showerror('错误', f'图片读取失败：{e}')
            return

        self.current_image = image
        self.current_frame = None
        self.show_image(image)
        self.status_label.config(text=f'状态：已选择图片 {os.path.basename(file_path)}')
        self.result_label.config(text='识别结果：无')

    def show_image(self, image):
        display = image.copy()
        display.thumbnail((740, 360))
        photo = ImageTk.PhotoImage(display)
        self.display_label.config(image=photo, text='')
        self.display_label.photo = photo

    # ---------- 摄像头 ----------
    def open_camera(self):
        if self.is_camera_open:
            return

        cap, index = open_camera_device()
        if cap is None:
            messagebox.showerror(
                '错误',
                '摄像头打开失败，请依次检查：\n'
                '1) Windows 设置 → 隐私和安全性 → 相机，允许桌面应用访问\n'
                '2) 关闭占用摄像头的程序（相机、腾讯会议、浏览器视频等）\n'
                '3) 笔记本可能有多个摄像头，程序已自动尝试索引 0~2')
            return

        self.cap = cap
        self.is_camera_open = True
        self.status_label.config(text=f'状态：摄像头已打开（索引 {index}）')

        threading.Thread(target=self.camera_read_loop, daemon=True).start()
        self.update_camera_display()

    def camera_read_loop(self):
        while self.is_camera_open and self.cap is not None:
            ok, frame = self.cap.read()
            if not ok:
                self.is_camera_open = False
                break

            self.current_frame = frame
            resized = cv2.resize(frame, (760, 380))

            try:
                self.frame_queue.put_nowait(resized)
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
                self.frame_queue.put_nowait(resized)

    def update_camera_display(self):
        if not self.is_camera_open:
            return

        try:
            frame = self.frame_queue.get_nowait()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
            self.display_label.config(image=photo, text='')
            self.display_label.photo = photo
        except queue.Empty:
            pass

        self.root.after(30, self.update_camera_display)

    def close_camera(self):
        self.is_camera_open = False
        cap = self.cap
        self.cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        try:
            self.status_label.config(text='状态：摄像头已关闭')
            self.display_label.config(image='', text='未选择图片 / 未打开摄像头')
            self.display_label.photo = None
        except Exception:
            pass

    def take_snapshot(self):
        if self.current_frame is None:
            messagebox.showwarning('提示', '当前没有摄像头画面')
            return

        save_path = f'camera_{time.strftime("%Y%m%d_%H%M%S")}.jpg'
        cv2.imwrite(save_path, self.current_frame)
        messagebox.showinfo('保存成功', f'已保存为：{save_path}')

    def save_current(self):
        timestamp = time.strftime('%Y%m%d_%H%M%S')

        if self.current_frame is not None:
            save_path = f'camera_{timestamp}.jpg'
            cv2.imwrite(save_path, self.current_frame)
        elif self.current_image is not None:
            save_path = f'image_{timestamp}.png'
            self.current_image.save(save_path)
        else:
            messagebox.showwarning('提示', '当前没有可保存的画面')
            return

        messagebox.showinfo('保存成功', f'已保存为：{save_path}')

    # ---------- 预测 ----------
    def predict_button_click(self):
        if self.is_camera_open and self.current_frame is not None:
            self.run_predict(self.current_frame)
        elif self.current_image is not None:
            self.run_predict(self.current_image)
        else:
            messagebox.showwarning('提示', '请先选择本地图片或打开摄像头！')

    def run_predict(self, frame):
        if not self.models_dict:
            self.result_label.config(text='识别结果：模型未加载')
            return

        mode = self.mode_key()
        try:
            pred_class, confidence = predict_by_mode(
                frame, mode, self.models_dict, self.class_names, self.device)
            if pred_class is None:
                self.result_label.config(text='识别结果：该模式模型不可用')
                return
            self.result_label.config(
                text=f'识别结果：{pred_class}\n模式：{MODE_LABELS[mode]}    置信度：{confidence}%')
        except Exception as e:
            self.result_label.config(text=f'识别结果：预测失败（{e}）')

    def eval_models(self):
        if not self.models_dict:
            messagebox.showwarning('提示', '模型未加载')
            return

        self.eval_button.config(state=tk.DISABLED)
        self.progress.start(10)
        self.result_queue = queue.Queue()

        def worker():
            try:
                result = evaluate_all(self.models_dict, self.class_names)
                self.result_queue.put(result)
            except Exception as e:
                self.result_queue.put({'error': str(e)})

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(200, self.poll_eval_result)

    def poll_eval_result(self):
        try:
            result = self.result_queue.get_nowait()
        except queue.Empty:
            self.root.after(200, self.poll_eval_result)
            return

        self.progress.stop()
        self.eval_button.config(state=tk.NORMAL)

        if 'error' in result:
            messagebox.showerror('错误', f'评估失败：{result["error"]}')
            return

        lines = ['测试集准确率：']
        for key, acc in result.items():
            lines.append(f'{MODE_LABELS.get(key, key)}：{acc:.4f} ({acc * 100:.2f}%)')
        messagebox.showinfo('评估结果', '\n'.join(lines))

    def on_close(self):
        self.close_camera()
        self.root.destroy()


def start_main_window():
    root = tk.Tk()
    DistillationPredictorApp(root)
    root.mainloop()


if __name__ == '__main__':
    login_root = tk.Tk()
    LoginWindow(login_root)
    login_root.mainloop()
