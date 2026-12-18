import os

# 保证从任意目录启动都能找到数据与模型
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

USER_INFO_PATH = 'user_info.txt'
FALLBACK_CLASSES = ['尺子', '本子', '杯子', '橡皮', '笔', '订书机']

# 两套模型：四层 CNN 与 ResNet18
MODEL_CHOICES = [
    ('四层 CNN 教师（128）', 'models/stationery_classification_model.pth'),
    ('四层 CNN 学生（128）', 'models/distilled_stationery_model.pth'),
    ('ResNet18 教师（224）', 'models/resnet18_stationery_model.pth'),
    ('ResNet18 学生（224）', 'models/distilled_resnet18_model.pth'),
    ('AlexNet 教师（224）', 'models/alexnet_stationery_model.pth'),
    ('AlexNet 学生（224）', 'models/distilled_alexnet_model.pth'),
    ('ResNet50 微调（224）', 'models/resnet50_stationery_model.pth'),
    ('ResNet50 从零（224）', 'models/resnet50_scratch_stationery_model.pth'),
    ('ResNet101 微调（224）', 'models/resnet101_stationery_model.pth'),
]

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

PREDICT_TRANSFORM = transforms.Compose([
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


class StationeryCNN(nn.Module):
    """四层卷积网络（与 3.train_cnn.py 一致）"""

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
    """ResNet18 迁移学习模型（与 3.train_resnet18.py 一致）"""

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


def load_model(model_path):
    """按 checkpoint 里的 arch 字段构建对应模型"""
    if not os.path.exists(model_path):
        return None, DEVICE, FALLBACK_CLASSES, 'cnn'

    try:
        checkpoint = torch.load(model_path, map_location=DEVICE)
        class_names = checkpoint.get('class_names', FALLBACK_CLASSES)
        arch = checkpoint.get('arch', 'cnn')
        model = build_model(arch, len(class_names))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(DEVICE)
        model.eval()
        return model, DEVICE, class_names, arch
    except Exception as e:
        messagebox.showwarning('提示', f'模型加载失败：{e}')
        return None, DEVICE, FALLBACK_CLASSES, 'cnn'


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
            # 复用同一个窗口，避免 destroy 后新建 Tk 在部分 Windows 环境不显示
            for widget in self.root.winfo_children():
                widget.destroy()
            try:
                ClassifierApp(self.root)
                self.root.lift()
            except Exception as e:
                messagebox.showerror('错误', f'主界面启动失败：{e}')
        else:
            messagebox.showerror('登录失败', '用户名或密码错误！')


class ClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title('文具图像分类器')
        self.root.geometry('720x700')

        self.model = None
        self.device = DEVICE
        self.class_names = FALLBACK_CLASSES
        self.arch = 'cnn'
        self.current_image = None
        self.current_path = ''

        self.build_ui()
        apply_theme(self.root)

        # 默认加载第一套模型
        self.model_select.current(0)
        self.switch_model()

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

        model_frame = tk.Frame(self.root)
        model_frame.pack(pady=4)
        tk.Label(model_frame, text='模型：', font=('SimHei', 11)).grid(row=0, column=0)
        self.model_select = ttk.Combobox(model_frame, width=22, state='readonly',
                                         values=[name for name, _ in MODEL_CHOICES])
        self.model_select.grid(row=0, column=1)
        self.model_select.bind('<<ComboboxSelected>>', lambda event: self.switch_model())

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

    def switch_model(self):
        index = self.model_select.current()
        if index < 0:
            return
        name, path = MODEL_CHOICES[index]

        if not os.path.exists(path):
            self.model = None
            self.result_label.config(
                text=f'{name}：模型文件不存在\n{os.path.abspath(path)}')
            self.predict_button.config(state=tk.DISABLED)
            return

        self.model, self.device, self.class_names, self.arch = load_model(path)

        if self.model is None:
            self.result_label.config(text=f'{name}：模型加载失败（结构与权重不匹配）')
            self.predict_button.config(state=tk.DISABLED)
        else:
            self.result_label.config(text=f'已加载 {name}，请选择图片')
            self.predict_button.config(state=tk.NORMAL if self.current_image else tk.DISABLED)

    def _transform(self):
        return PREDICT_TRANSFORM if self.arch == 'cnn' else RESNET_TRANSFORM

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
        self.image_label.photo = photo

        self.path_label.config(text=f'图片路径：{file_path}')
        self.result_label.config(text='预测结果：无')
        self.predict_button.config(state=tk.NORMAL if self.model else tk.DISABLED)

    def predict(self):
        if self.model is None:
            messagebox.showwarning('提示', '模型未加载，无法预测')
            return
        if self.current_image is None:
            messagebox.showwarning('提示', '请先选择一张图片！')
            return

        try:
            img_tensor = self._transform()(self.current_image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(img_tensor)
                prob = torch.softmax(outputs, dim=1)
                confidence, pred_idx = torch.max(prob, 1)

            pred_class = self.class_names[pred_idx.item()]
            confidence = round(confidence.item() * 100, 2)
            model_name = MODEL_CHOICES[self.model_select.current()][0]
            self.result_label.config(
                text=f'预测结果：{pred_class}\n置信度：{confidence}%（{model_name}）')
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
