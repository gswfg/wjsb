import os
import time

import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox

# ==================== 1. 基本配置 ====================
MODEL_PATH = 'models/stationery_classification_model.pth'
USER_INFO_PATH = 'user_info.txt'
IMG_SIZE = (128, 128)

# 模型缺失时的兜底类别（顺序与训练时 ImageFolder 的排序一致）
FALLBACK_CLASSES = ['尺子', '本子', '杯子', '橡皮', '笔', '订书机']

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 预处理必须与训练/测试阶段完全一致
PREDICT_TRANSFORM = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# ==================== 2. 模型结构（与 3.train_cnn.py 完全一致） ====================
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
            nn.Dropout(0.5),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# ==================== 3. 工具函数 ====================
def load_user_info(path=USER_INFO_PATH):
    """读取账号文件，支持 用户名:密码 / 用户名 / 密码 / 用户名 密码 三种写法"""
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


def load_model(model_path=MODEL_PATH):
    """加载模型，返回 (模型, 设备, 类别列表)；失败返回 (None, 设备, [])"""
    if not os.path.exists(model_path):
        print(f'未找到模型文件：{model_path}')
        return None, DEVICE, []

    try:
        checkpoint = torch.load(model_path, map_location=DEVICE)
        class_names = checkpoint.get('class_names', FALLBACK_CLASSES)
        model = StationeryCNN(num_classes=len(class_names))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(DEVICE)
        model.eval()
        print(f'模型加载成功：{model_path}')
        print(f'类别：{class_names}')
        return model, DEVICE, class_names
    except Exception as e:
        print(f'模型加载失败：{e}')
        return None, DEVICE, []


# ==================== 4. 登录窗口 ====================
class LoginWindow:
    def __init__(self, root):
        self.root = root
        self.root.title('文具识别系统 - 登录')
        self.root.geometry('360x220')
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
            self.root.destroy()
            start_main_window()
        else:
            messagebox.showerror('登录失败', '用户名或密码错误！')


# ==================== 5. 主界面 ====================
class ClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title('文具图像分类器（摄像头版）')
        self.root.geometry('760x700')

        # 模型只在初始化时加载一次
        self.model, self.device, self.class_names = load_model()
        self.transform = PREDICT_TRANSFORM

        self.cap = None
        self.is_camera_open = False
        self.current_frame = None      # 摄像头原帧（BGR）
        self.current_image = None      # 当前显示的 PIL 图片
        self.frame_count = 0

        self.build_ui()

        if self.model is None:
            for button in (self.local_button, self.open_button, self.save_button):
                button.config(state=tk.DISABLED)
            self.result_label.config(text='识别结果：模型加载失败，请先运行 3.train_cnn.py')

    def build_ui(self):
        tk.Label(self.root, text='文具图像分类器', font=('SimHei', 18, 'bold')).pack(pady=8)

        self.preview_label = tk.Label(self.root, text='未选择图片 / 未打开摄像头',
                                      bg='#f0f0f0', width=640, height=360,
                                      relief=tk.SUNKEN)
        self.preview_label.pack(padx=16, pady=6)

        self.status_label = tk.Label(self.root, text='状态：未选择图片 / 未打开摄像头',
                                     font=('SimHei', 11), fg='#555555')
        self.status_label.pack(pady=2)

        self.result_label = tk.Label(self.root, text='识别结果：无',
                                     font=('SimHei', 14, 'bold'), fg='#1a5fb4',
                                     wraplength=680, justify=tk.CENTER)
        self.result_label.pack(pady=4)

        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=8)

        self.local_button = tk.Button(button_frame, text='选择本地图片', width=14,
                                      command=self.choose_image)
        self.local_button.grid(row=0, column=0, padx=6)

        self.open_button = tk.Button(button_frame, text='打开摄像头', width=14,
                                     command=self.open_camera)
        self.open_button.grid(row=0, column=1, padx=6)

        self.close_button = tk.Button(button_frame, text='关闭摄像头', width=14,
                                      command=self.close_camera)
        self.close_button.grid(row=0, column=2, padx=6)

        self.save_button = tk.Button(button_frame, text='保存当前画面', width=14,
                                     command=self.save_current)
        self.save_button.grid(row=0, column=3, padx=6)

        self.snapshot_button = tk.Button(button_frame, text='拍照', width=14,
                                         command=self.take_snapshot)
        self.snapshot_button.grid(row=0, column=4, padx=6)

        self.root.protocol('WM_DELETE_WINDOW', self.on_close)

    # ---------- 本地图片 ----------
    def choose_image(self):
        # 选图前先关闭摄像头，停止画面刷新
        if self.is_camera_open:
            self.close_camera()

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
        self.status_label.config(text=f'状态：已选择本地图片 {os.path.basename(file_path)}')
        self.predict_and_show(image)

    def show_image(self, image):
        display = image.copy()
        display.thumbnail((640, 360))
        photo = ImageTk.PhotoImage(display)
        self.preview_label.config(image=photo, text='')
        self.preview_label.photo = photo

    # ---------- 摄像头 ----------
    def open_camera(self):
        if self.model is None:
            messagebox.showwarning('提示', '模型未加载，无法识别')
            return
        if self.is_camera_open:
            return

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap.release()
            messagebox.showerror('错误', '摄像头打开失败，请检查设备是否被占用')
            return

        self.cap = cap
        self.is_camera_open = True
        self.frame_count = 0
        self.status_label.config(text='状态：摄像头已打开')
        self.update_camera()

    def update_camera(self):
        if not self.is_camera_open or self.cap is None:
            return

        ok, frame = self.cap.read()
        if not ok:
            messagebox.showerror('错误', '摄像头读取失败，已自动关闭')
            self.close_camera()
            return

        self.current_frame = frame
        self.frame_count += 1

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.show_image(image)

        # 每 10 帧识别一次，避免占满 CPU
        if self.frame_count % 10 == 0:
            self.predict_and_show(image, update_image=False)

        self.root.after(30, self.update_camera)

    def close_camera(self):
        self.is_camera_open = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.current_frame = None
        self.status_label.config(text='状态：摄像头已关闭')
        self.preview_label.config(image='', text='未选择图片 / 未打开摄像头')
        self.preview_label.photo = None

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

    def take_snapshot(self):
        """拍照：截取当前摄像头帧并立即识别"""
        if not self.is_camera_open or self.current_frame is None:
            messagebox.showwarning('提示', '请先打开摄像头')
            return

        image = Image.fromarray(cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB))
        self.current_image = image
        self.show_image(image)
        self.status_label.config(text='状态：已拍照')
        self.predict_and_show(image, update_image=False)

    # ---------- 预测 ----------
    def predict_and_show(self, image, update_image=True):
        if self.model is None:
            self.result_label.config(text='识别结果：模型未加载')
            return

        try:
            tensor = self.transform(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(tensor)
                prob = torch.softmax(outputs, dim=1)
                confidence, pred_idx = torch.max(prob, 1)

            pred_class = self.class_names[pred_idx.item()]
            confidence = round(confidence.item() * 100, 2)
            self.result_label.config(text=f'识别结果：{pred_class}    置信度：{confidence}%')
        except Exception as e:
            self.result_label.config(text=f'识别结果：预测失败（{e}）')

    # ---------- 退出 ----------
    def on_close(self):
        self.close_camera()
        self.root.destroy()


def start_main_window():
    root = tk.Tk()
    ClassifierApp(root)
    root.mainloop()


if __name__ == '__main__':
    login_root = tk.Tk()
    LoginWindow(login_root)
    login_root.mainloop()
