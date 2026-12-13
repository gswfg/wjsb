import os
import time

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

IMG_SIZE = (128, 128)
FALLBACK_CLASSES = ['尺子', '本子', '杯子', '橡皮', '笔', '订书机']

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

TRANSFORM = transforms.Compose([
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


class Predictor:
    """加载教师/学生模型并做预测，模型文件更新后自动重新加载"""

    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.cache = {}

    def _load(self, filename):
        path = os.path.join(self.model_dir, filename)
        if not os.path.isfile(path):
            return None

        mtime = os.path.getmtime(path)
        cached = self.cache.get(filename)
        if cached is not None and cached['mtime'] == mtime:
            return cached

        try:
            checkpoint = torch.load(path, map_location=DEVICE)
            class_names = checkpoint.get('class_names', FALLBACK_CLASSES)
            model = StationeryCNN(num_classes=len(class_names))
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(DEVICE)
            model.eval()

            info = {
                'mtime': mtime,
                'model': model,
                'class_names': class_names,
                'accuracy': checkpoint.get('final_accuracy', checkpoint.get('best_test_acc')),
                'epochs': checkpoint.get('epochs', checkpoint.get('epoch')),
                'file_size': os.path.getsize(path),
                'updated_at': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(mtime)),
                'path': path,
            }
            self.cache[filename] = info
            return info
        except Exception as e:
            print(f'模型加载失败 {filename}：{e}')
            return None

    def teacher(self):
        return self._load('stationery_classification_model.pth')

    def student(self):
        return self._load('distilled_stationery_model.pth')

    def available_modes(self):
        modes = []
        if self.teacher():
            modes.append('teacher')
        if self.student():
            modes.append('student')
        if self.teacher() and self.student():
            modes.append('ensemble')
        return modes

    def predict(self, image, mode='ensemble'):
        """返回 dict：class / confidence / probs / mode"""
        teacher = self.teacher()
        student = self.student()

        if mode == 'teacher' and teacher is None:
            mode = 'ensemble' if student else 'teacher'
        if mode == 'student' and student is None:
            mode = 'ensemble' if teacher else 'student'
        if mode == 'ensemble' and (teacher is None or student is None):
            mode = 'teacher' if teacher else 'student'

        img_tensor = TRANSFORM(image.convert('RGB')).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            if mode == 'teacher' and teacher:
                logits = teacher['model'](img_tensor)
                class_names = teacher['class_names']
            elif mode == 'student' and student:
                logits = student['model'](img_tensor)
                class_names = student['class_names']
            elif teacher and student:
                logits = (teacher['model'](img_tensor) + student['model'](img_tensor)) / 2.0
                class_names = teacher['class_names']
            else:
                return None

            prob = torch.softmax(logits, dim=1)[0]
            confidence, index = torch.max(prob, 0)

        probs = [{'name': class_names[i], 'value': round(float(prob[i]) * 100, 2)}
                 for i in range(len(class_names))]
        probs.sort(key=lambda item: item['value'], reverse=True)

        return {
            'class': class_names[index.item()],
            'confidence': round(float(confidence) * 100, 2),
            'probs': probs,
            'mode': mode,
        }

    def model_info(self):
        """给管理员页面用的模型信息"""
        result = {}
        for key, loader in (('teacher', self.teacher), ('student', self.student)):
            info = loader()
            if info is None:
                result[key] = None
            else:
                result[key] = {
                    'accuracy': info['accuracy'],
                    'epochs': info['epochs'],
                    'file_size': round(info['file_size'] / 1024 / 1024, 2),
                    'updated_at': info['updated_at'],
                    'class_names': info['class_names'],
                    'path': info['path'],
                }
        return result
