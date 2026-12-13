import os
import queue
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

MODEL_DIR = 'models'
TEACHER_MODEL_PATH = 'models/stationery_classification_model.pth'
STUDENT_MODEL_PATH = 'models/distilled_stationery_model.pth'
USER_INFO_PATH = 'user_info.txt'

IMG_SIZE = (128, 128)
FALLBACK_CLASSES = ['尺子', '本子', '杯子', '橡皮', '笔', '订书机']

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

PREDICT_TRANSFORM = transforms.Compose([
    transforms.Resize(IMG_SIZE),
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


def load_single_model(model_path, device):
    """加载单个模型，返回 (模型, 类别列表, 类别数)"""
    if not os.path.exists(model_path):
        print(f'未找到模型文件：{model_path}')
        return None, [], 0

    try:
        checkpoint = torch.load(model_path, map_location=device)
        class_names = checkpoint.get('class_names', FALLBACK_CLASSES)
        model = StationeryCNN(num_classes=len(class_names))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        return model, class_names, len(class_names)
    except Exception as e:
        print(f'模型加载失败：{model_path}（{e}）')
        return None, [], 0


def load_ensemble_models(teacher_path, student_path, device):
    """加载教师 + 学生，并校验类别数与类别顺序"""
    teacher_model, teacher_classes, teacher_num = load_single_model(teacher_path, device)
    student_model, student_classes, student_num = load_single_model(student_path, device)

    if teacher_model is None or student_model is None:
        return teacher_model, student_model, device, teacher_classes

    if teacher_num != student_num:
        messagebox.showerror('错误', f'类别数不一致！教师：{teacher_num} | 学生：{student_num}')
        return None, None, device, []

    if teacher_classes != student_classes:
        messagebox.showerror('错误',
                             f'类别顺序不一致！\n教师：{teacher_classes}\n学生：{student_classes}')
        return None, None, device, []

    return teacher_model, student_model, device, teacher_classes


def to_pil_image(frame):
    """把摄像头 BGR 帧或 PIL 图片统一转成 RGB 图片"""
    if isinstance(frame, np.ndarray):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
    return frame.convert('RGB')


def predict_single_frame(frame, model, class_names, device):
    """单模型预测"""
    image = to_pil_image(frame)
    img_tensor = PREDICT_TRANSFORM(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(img_tensor)
        prob = torch.softmax(logits, dim=1)
        confidence, pred_idx = torch.max(prob, 1)

    return class_names[pred_idx.item()], round(confidence.item() * 100, 2)


def predict_ensemble_frame(frame, teacher_model, student_model, class_names, device):
    """集成预测：先平均 logits，再 softmax"""
    image = to_pil_image(frame)
    img_tensor = PREDICT_TRANSFORM(image).unsqueeze(0).to(device)

    with torch.no_grad():
        teacher_logits = teacher_model(img_tensor)
        student_logits = student_model(img_tensor)
        ensemble_logits = (teacher_logits + student_logits) / 2.0
        prob = torch.softmax(ensemble_logits, dim=1)
        confidence, pred_idx = torch.max(prob, 1)

    return class_names[pred_idx.item()], round(confidence.item() * 100, 2)


def evaluate_ensemble_accuracy(teacher_model, student_model, class_names,
                               data_dir, result_queue, device=DEVICE):
    """在测试集上分别评估教师、学生、集成的准确率"""
    test_dir = os.path.join(data_dir, 'test')
    dataset = datasets.ImageFolder(test_dir, transform=PREDICT_TRANSFORM)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    teacher_correct = 0
    student_correct = 0
    ensemble_correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            teacher_logits = teacher_model(images)
            student_logits = student_model(images)
            ensemble_logits = (teacher_logits + student_logits) / 2.0

            _, teacher_pred = torch.max(teacher_logits, 1)
            _, student_pred = torch.max(student_logits, 1)
            _, ensemble_pred = torch.max(ensemble_logits, 1)

            teacher_correct += (teacher_pred == labels).sum().item()
            student_correct += (student_pred == labels).sum().item()
            ensemble_correct += (ensemble_pred == labels).sum().item()
            total += labels.size(0)

    result_queue.put((
        teacher_correct / total,
        student_correct / total,
        ensemble_correct / total,
        f'评估完成，测试集 {total} 张'
    ))


# ==================== 登录窗口 ====================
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


# ==================== 主界面 ====================
class DistillationPredictorApp:
    def __init__(self, root, teacher_path=TEACHER_MODEL_PATH,
                 student_path=STUDENT_MODEL_PATH):
        self.root = root
        self.root.title('文具识别（教师 + 学生 + 集成）')
        self.root.geometry('820x760')

        self.teacher_model, self.student_model, self.device, self.class_names = \
            load_ensemble_models(teacher_path, student_path, DEVICE)

        self.cap = None
        self.is_camera_open = False
        self.current_frame = None
        self.current_image = None
        self.frame_queue = queue.Queue(maxsize=1)

        self.build_ui()

        if self.teacher_model is None or self.student_model is None:
            self.predict_button.config(state=tk.DISABLED)
            self.result_label.config(text='识别结果：模型未加载完整')

    def build_ui(self):
        tk.Label(self.root, text='文具识别系统（教师 + 学生）',
                 font=('SimHei', 18, 'bold')).pack(pady=8)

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

        mode_frame = tk.Frame(self.root)
        mode_frame.pack(pady=4)

        tk.Label(mode_frame, text='预测模式：', font=('SimHei', 11)).grid(row=0, column=0)
        self.mode_var = tk.StringVar(value='集成模型')
        self.mode_box = ttk.Combobox(mode_frame, textvariable=self.mode_var, width=16,
                                     state='readonly',
                                     values=['单模型-教师', '单模型-学生', '集成模型'])
        self.mode_box.grid(row=0, column=1, padx=6)

        self.predict_button = tk.Button(self.root, text='执行预测', width=16,
                                        command=self.predict_button_click)
        self.predict_button.pack(pady=6)

        self.save_button = tk.Button(self.root, text='保存当前画面', width=16,
                                     command=self.save_current)
        self.save_button.pack(pady=2)

        self.eval_button = tk.Button(self.root, text='评估集成准确率', width=16,
                                     command=self.eval_ensemble_accuracy)
        self.eval_button.pack(pady=2)

        self.progress = ttk.Progressbar(self.root, mode='indeterminate', length=320)
        self.progress.pack(pady=4)

        self.result_label = tk.Label(self.root, text='识别结果：无', font=('SimHei', 15, 'bold'),
                                     fg='#1a5fb4', wraplength=700, justify=tk.CENTER)
        self.result_label.pack(pady=8)

        self.root.protocol('WM_DELETE_WINDOW', self.on_close)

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

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap.release()
            messagebox.showerror('错误', '摄像头打开失败，请检查设备是否被占用')
            return

        self.cap = cap
        self.is_camera_open = True
        self.status_label.config(text='状态：摄像头已打开')

        # 子线程只负责读帧，不操作任何 Tk 控件
        thread = threading.Thread(target=self.camera_read_loop, daemon=True)
        thread.start()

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
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.status_label.config(text='状态：摄像头已关闭')
        self.display_label.config(image='', text='未选择图片 / 未打开摄像头')
        self.display_label.photo = None

    def take_snapshot(self):
        if self.current_frame is None:
            messagebox.showwarning('提示', '当前没有摄像头画面')
            return

        save_path = f'camera_{time.strftime("%Y%m%d_%H%M%S")}.jpg'
        cv2.imwrite(save_path, self.current_frame)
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
        if self.teacher_model is None or self.student_model is None:
            self.result_label.config(text='识别结果：模型未加载完整')
            return

        mode = self.mode_var.get()

        try:
            if mode == '单模型-教师':
                pred_class, confidence = predict_single_frame(
                    frame, self.teacher_model, self.class_names, self.device)
                mode_text = '教师模型'
            elif mode == '单模型-学生':
                pred_class, confidence = predict_single_frame(
                    frame, self.student_model, self.class_names, self.device)
                mode_text = '学生模型'
            else:
                pred_class, confidence = predict_ensemble_frame(
                    frame, self.teacher_model, self.student_model, self.class_names, self.device)
                mode_text = '集成模型'

            self.result_label.config(
                text=f'识别结果：{pred_class}\n模式：{mode_text}    置信度：{confidence}%')
        except Exception as e:
            self.result_label.config(text=f'识别结果：预测失败（{e}）')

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

    def eval_ensemble_accuracy(self):
        if self.teacher_model is None or self.student_model is None:
            messagebox.showwarning('提示', '模型未加载完整，无法评估')
            return

        test_dir = os.path.join('.', 'stationery_images_split', 'test')
        if not os.path.isdir(test_dir):
            messagebox.showwarning('提示', '未找到测试集目录，请先运行 2.split_data.py')
            return

        self.eval_button.config(state=tk.DISABLED)
        self.progress.start(10)
        self.result_queue = queue.Queue()

        def worker():
            try:
                evaluate_ensemble_accuracy(self.teacher_model, self.student_model,
                                           self.class_names, './stationery_images_split',
                                           self.result_queue, self.device)
            except Exception as e:
                self.result_queue.put((0, 0, 0, f'评估失败：{e}'))

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(100, self.poll_eval_result)

    def poll_eval_result(self):
        try:
            teacher_acc, student_acc, ensemble_acc, message = self.result_queue.get_nowait()
        except queue.Empty:
            self.root.after(100, self.poll_eval_result)
            return

        self.progress.stop()
        self.eval_button.config(state=tk.NORMAL)

        if '失败' in message:
            messagebox.showerror('错误', message)
            return

        messagebox.showinfo(
            '评估结果',
            f'{message}\n\n'
            f'教师模型：{teacher_acc:.4f} ({teacher_acc * 100:.2f}%)\n'
            f'学生模型：{student_acc:.4f} ({student_acc * 100:.2f}%)\n'
            f'集成模型：{ensemble_acc:.4f} ({ensemble_acc * 100:.2f}%)'
        )

    def on_close(self):
        self.close_camera()
        self.root.destroy()


def start_main_window():
    root = tk.Tk()
    DistillationPredictorApp(root, TEACHER_MODEL_PATH, STUDENT_MODEL_PATH)
    root.mainloop()


if __name__ == '__main__':
    login_root = tk.Tk()
    LoginWindow(login_root)
    login_root.mainloop()
