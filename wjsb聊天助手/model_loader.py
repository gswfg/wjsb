# -*- coding: utf-8 -*-
"""
=============================================================================
通用模型加载器 —— 按 checkpoint 里的 model_name 自动还原架构
=============================================================================
支持五种模型（与 8.model_compare.py 完全一致）：
    stationery_cnn      : 自研小 CNN（从零）
    alexnet             : AlexNet（ImageNet 预训练微调）
    resnet18            : ResNet18（ImageNet 预训练微调，老师指定 / 默认最优）
    resnet50_scratch    : ResNet50（从零训练）
    resnet50_finetune   : ResNet50（ImageNet 预训练微调）

各训练脚本、GUI、Web 共用这一份加载逻辑，避免每个文件重复定义模型类。
构建网络时用 weights=None（不联网下载），权重完全来自本地 checkpoint。

用法：
    from model_loader import load_checkpoint, build_preprocess
    model, names, img_size, meta = load_checkpoint(path, device)
    preprocess = build_preprocess(img_size)
=============================================================================
"""

import os
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18, resnet50, alexnet

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
# 新版 6 类体系（聊天助手）；旧 checkpoint 仍按其自身 class_names 读取
DEFAULT_CLASSES = ["订书机", "笔", "本子", "尺子", "橡皮", "杯子"]


class StationeryCNN(nn.Module):
    """自研 4 层卷积小网络（基线模型）。"""
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(128 * 8 * 8, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def _build_architecture(model_name, num_classes):
    """根据名称构建空架构（不加载预训练权重），分类头改为 num_classes。"""
    if model_name == "resnet18":
        m = resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if model_name in ("resnet50_scratch", "resnet50_finetune"):
        m = resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if model_name == "alexnet":
        m = alexnet(weights=None)
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, num_classes)
        return m
    # 未知名称一律按自研小 CNN 处理（兼容旧 checkpoint）
    return StationeryCNN(num_classes)


def load_checkpoint(path, device=None):
    """
    读取 checkpoint，返回 (model, class_names, img_size, meta)。
    meta 含 model_name / accuracy / epochs / best_epoch 等信息。
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到模型文件：{path}")

    ck = torch.load(path, map_location="cpu", weights_only=False)
    names = ck.get("class_names") or DEFAULT_CLASSES
    model_name = ck.get("model_name", "stationery_cnn")
    img_size = int(ck.get("img_size", 128))
    num_classes = len(names)

    model = _build_architecture(model_name, num_classes)
    model.load_state_dict(ck["model_state_dict"])
    model = model.to(device)
    model.eval()

    meta = {
        "model_name": model_name,
        "accuracy": float(ck.get("best_accuracy", ck.get("final_accuracy", 0.0))),
        "epochs": int(ck.get("best_epoch", ck.get("epochs", 0))),
        "classes": names,
    }
    return model, names, img_size, meta


def build_preprocess(img_size=128):
    """推理预处理：缩放到 img_size、转张量、ImageNet 标准化。"""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
