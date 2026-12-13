import os
import time

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox

MODEL_PATH = 'models/stationery_classification_model.pth'
USER_INFO_PATH = 'user_info.txt'
IMG_SIZE = (128, 128)

# 模型缺失时的兜底类别，保证界面仍能打开
FALLBACK_CLASSES = ['尺子', '本子', '杯子', '橡皮', '笔', '订书机']

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

PREDICT_TRANSFORM = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


class StationeryCNN(nn.Module):
    """与 3.train_cnn.py 完全一致的四层卷积网络"""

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


def load_user_info(path=USER_INFO_PATH):
    """读取账号文件，支持 用户名:密码 / 用户名/密码 / 用户名 密码 三种写法"""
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


def load_model():
    """加载模型；失败时返回兜底类别，界面仍可运行"""
    if not os.path.exists(MODEL_PATH):
        messagebox.showwarning('提示', '未找到模型文件！\n仍可运行界面，但无法预测')
        return None, DEVICE, FALLBACK_CLASSES

    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        class_names = checkpoint.get('class_names', FALLBACK_CLASSES)
        model = StationeryCNN(num_classes=len(class_names))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(DEVICE)
        model.eval()
        return model, DEVICE, class_names
    except Exception as e:
        messagebox.showwarning('提示', f'模型加载失败：{e}\n仍可运行界面，但无法预测')
        return None, DEVICE, FALLBACK_CLASSES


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


class ClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title('文具图像分类器')
        self.root.geometry('720x640')

        self.model, self.device, self.class_names = load_model()
        self.transform = PREDICT_TRANSFORM
        self.current_image = None
        self.current_path = ''

        self.build_ui()

    def build_ui(self):
        tk.Label(self.root, text='文具图像分类器', font=('SimHei', 18, 'bold')).pack(pady=8)

        self.image_frame = tk.Frame(self.root, width=520, height=300, bg='#f0f0f0',
                                    relief=tk.SUNKEN, borderwidth=2)
        self.image_frame.pack(pady=6)
        self.image_frame.pack_propagate(False)

        self.image_label = tk.Label(self.image_frame, text='未选择图片', bg='#f0f0f0',
                                    font=('SimHei', 12))
        self.image_label.pack(expand=True)

        self.path_label = tk.Label(self.root, text='图片路径：-', font=('SimHei', 9), fg='#666666')
        self.path_label.pack(pady=2)

        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=8)

        self.select_button = tk.Button(button_frame, text='选择文具图片', width=14,
                                       command=self.choose_image)
        self.select_button.grid(row=0, column=0, padx=8)

        self.predict_button = tk.Button(button_frame, text='开始预测', width=14,
                                        command=self.predict, state=tk.DISABLED)
        self.predict_button.grid(row=0, column=1, padx=8)

        self.result_label = tk.Label(self.root, text='预测结果：无', font=('SimHei', 14, 'bold'),
                                     fg='#1a5fb4', wraplength=560, justify=tk.CENTER)
        self.result_label.pack(pady=10)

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
        self.current_path = file_path

        display = image.copy()
        display.thumbnail((500, 280))
        photo = ImageTk.PhotoImage(display)
        self.image_label.config(image=photo, text='')
        self.image_label.photo = photo      # 必须持有引用，否则图片会被回收变空白

        self.path_label.config(text=f'图片路径：{file_path}')
        self.result_label.config(text='预测结果：无')
        self.predict_button.config(state=tk.NORMAL)

    def predict(self):
        if self.model is None:
            messagebox.showwarning('提示', '模型未加载，无法预测')
            return
        if self.current_image is None:
            messagebox.showwarning('提示', '请先选择一张图片！')
            return

        try:
            img_tensor = self.transform(self.current_image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(img_tensor)
                prob = torch.softmax(outputs, dim=1)
                confidence, pred_idx = torch.max(prob, 1)

            pred_class = self.class_names[pred_idx.item()]
            confidence = round(confidence.item() * 100, 2)
            self.result_label.config(text=f'预测结果：{pred_class}\n置信度：{confidence}%')
        except Exception as e:
            messagebox.showerror('错误', f'预测失败：{e}')


def start_main_window():
    root = tk.Tk()
    ClassifierApp(root)
    root.mainloop()


if __name__ == '__main__':
    login_root = tk.Tk()
    LoginWindow(login_root)
    login_root.mainloop()
