import os
import time

import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

FALLBACK_CLASSES = ['尺子', '本子', '杯子', '橡皮', '笔', '订书机']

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

MODEL_FILES = {
    'cnn': ('四层 CNN（教师）', 'stationery_classification_model.pth'),
    'student': ('四层 CNN（学生）', 'distilled_stationery_model.pth'),
    'resnet': ('ResNet18（教师）', 'resnet18_stationery_model.pth'),
    'resnet_student': ('ResNet18（学生）', 'distilled_resnet18_model.pth'),
    'alexnet': ('AlexNet（教师）', 'alexnet_stationery_model.pth'),
    'alexnet_student': ('AlexNet（学生）', 'distilled_alexnet_model.pth'),
    'resnet50': ('ResNet50（微调）', 'resnet50_stationery_model.pth'),
    'resnet50_scratch': ('ResNet50（从零）', 'resnet50_scratch_stationery_model.pth'),
    'resnet101': ('ResNet101（微调）', 'resnet101_stationery_model.pth'),
}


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


class Predictor:
    """加载多套模型（CNN / ResNet18），支持单模型与集成预测"""

    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.cache = {}

    def _load(self, key):
        label, filename = MODEL_FILES[key]
        path = os.path.join(self.model_dir, filename)

        if not os.path.isfile(path):
            return None

        mtime = os.path.getmtime(path)
        cached = self.cache.get(key)
        if cached is not None and cached['mtime'] == mtime:
            return cached

        try:
            checkpoint = torch.load(path, map_location=DEVICE)
            class_names = checkpoint.get('class_names', FALLBACK_CLASSES)
            arch = checkpoint.get('arch', 'cnn')
            model = build_model(arch, len(class_names))
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(DEVICE)
            model.eval()

            info = {
                'mtime': mtime,
                'key': key,
                'label': label,
                'model': model,
                'arch': arch,
                'class_names': class_names,
                'accuracy': checkpoint.get('final_accuracy', checkpoint.get('best_test_acc')),
                'epochs': checkpoint.get('epochs', checkpoint.get('epoch')),
                'file_size': os.path.getsize(path),
                'updated_at': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(mtime)),
                'path': path,
            }
            self.cache[key] = info
            return info
        except Exception as e:
            print(f'模型加载失败 {filename}：{e}')
            return None

    def available(self):
        return {key: self._load(key) for key in MODEL_FILES if self._load(key)}

    def available_modes(self):
        keys = list(self.available().keys())
        if len(keys) >= 2:
            keys.append('ensemble')
        return keys

    def predict(self, image, mode='ensemble'):
        """返回 dict：class / confidence / probs / mode"""
        entries = self.available()
        if not entries:
            return None

        if mode not in entries and mode != 'ensemble':
            mode = 'cnn' if 'cnn' in entries else list(entries)[0]

        if mode == 'ensemble':
            if len(entries) < 2:
                mode = 'cnn' if 'cnn' in entries else list(entries)[0]
            else:
                mode = 'ensemble'

        rgb = image.convert('RGB')
        class_names = list(entries.values())[0]['class_names']

        with torch.no_grad():
            if mode == 'ensemble':
                weights = {'cnn': 0.0, 'student': 0.0, 'resnet': 0.2, 'resnet_student': 0.1,
                  'alexnet': 0.0, 'alexnet_student': 0.1, 'resnet50': 0.3,
                  'resnet50_scratch': 0.0}
                available = {k: weights.get(k, 0) for k in entries}
                weight_sum = sum(available.values()) or 1.0
                logits = None
                for key, entry in entries.items():
                    if available[key] == 0:
                        continue
                    tensor = transform_for(entry['arch'])(rgb).unsqueeze(0).to(DEVICE)
                    out = entry['model'](tensor) * (available[key] / weight_sum)
                    logits = out if logits is None else logits + out
            else:
                entry = entries[mode]
                tensor = transform_for(entry['arch'])(rgb).unsqueeze(0).to(DEVICE)
                logits = entry['model'](tensor)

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
        result = {}
        for key in MODEL_FILES:
            info = self._load(key)
            if info is None:
                result[key] = None
            else:
                result[key] = {
                    'label': info['label'],
                    'arch': info['arch'],
                    'accuracy': info['accuracy'],
                    'epochs': info['epochs'],
                    'file_size': round(info['file_size'] / 1024 / 1024, 2),
                    'updated_at': info['updated_at'],
                    'class_names': info['class_names'],
                    'path': info['path'],
                }
        return result
