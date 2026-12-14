# -*- coding: utf-8 -*-
"""
=============================================================================
⑥ 知识蒸馏训练脚本（教师 -> 学生）
=============================================================================
对应原水果项目 6.distillation_cnn.py。

用训练好的教师模型（3.train_cnn.py 输出）的"软标签"指导学生模型训练。
教师与学生结构相同，属自我蒸馏实验，重点演示蒸馏机制。

前置条件：
    models/stationery_classification_model.pth（教师）必须存在
    stationery_images_split/ 必须存在

输出：models/distilled_stationery_model.pth（最优学生模型）

运行：python 6.distillation_cnn.py
=============================================================================
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.datasets import DatasetFolder
from PIL import Image
from tqdm import tqdm

from model_loader import load_checkpoint

# ---------------------- 全局配置 ----------------------
DATA_ROOT = "./stationery_images_split"
MODEL_DIR = "./models"
TEACHER_PATH = os.path.join(MODEL_DIR, "stationery_classification_model.pth")
STUDENT_SAVE_PATH = os.path.join(MODEL_DIR, "distilled_stationery_model.pth")
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 50
LR = 0.001
TEMPERATURE = 2.0                                   # 蒸馏温度 T
ALPHA = 2.0                                         # 软损失权重（实验性取值）
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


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
# 二、蒸馏损失函数
# =============================================================================
class DistillationLoss(nn.Module):
    """
    Loss = alpha * T^2 * KL(softmax(student/T) || softmax(teacher/T))
           + 1.0 * CrossEntropy(student, label)

    说明：
        - 温度 T 越大，软分布越平滑，"暗知识"越明显；T=1 退化为普通 softmax；
        - 乘 T^2 补偿梯度中的 1/T 因子，使软硬损失量级一致；
        - alpha 理论应取 [0,1]，本项目用 2.0 属实验性超参，课堂可讨论。
    """

    def __init__(self, temperature=10, alpha=0.7):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.kl_div = nn.KLDivLoss(reduction="batchmean")
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, student_logits, teacher_logits, labels):
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)
        soft_loss = self.kl_div(student_soft, teacher_soft) * (self.temperature ** 2)
        hard_loss = self.ce_loss(student_logits, labels)
        total_loss = self.alpha * soft_loss + 1.0 * hard_loss
        return total_loss, soft_loss, hard_loss


# =============================================================================
# 三、数据加载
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
        self.samples = samples
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image = self.samples[index]
        label = self.targets[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_dataloaders():
    """构建训练集（带增强）与测试集（基础预处理），返回两个 loader 与类别名。"""
    train_dir = os.path.join(DATA_ROOT, "train")
    test_dir = os.path.join(DATA_ROOT, "test")
    if not os.path.isdir(train_dir) or not os.path.isdir(test_dir):
        print("未找到划分后的数据集目录！请先运行 2.split_data.py")
        raise SystemExit(1)

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation(20),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    raw_train = DatasetFolder(train_dir, loader=custom_image_loader, extensions=exts)
    raw_test = DatasetFolder(test_dir, loader=custom_image_loader, extensions=exts)
    class_names = raw_train.classes

    def filter(raw, transform):
        samples, targets = [], []
        for idx in range(len(raw)):
            sample, target = raw[idx]
            if sample is not None:
                samples.append(sample)
                targets.append(target)
        return FilteredDataset(samples, targets, transform)

    train_ds = filter(raw_train, train_transform)
    test_ds = filter(raw_test, test_transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=True)
    return train_loader, test_loader, class_names


# =============================================================================
# 四、教师加载 / 评估
# =============================================================================
def load_teacher(device):
    if not os.path.exists(TEACHER_PATH):
        print(f"未找到教师模型：{TEACHER_PATH}\n请先运行 8.model_compare.py")
        raise SystemExit(1)
    model, class_names, img_size, meta = load_checkpoint(TEACHER_PATH, device)
    print(f"教师模型：{meta['model_name']}，准确率 {meta['accuracy']*100:.2f}%")
    for param in model.parameters():
        param.requires_grad = False                  # ★ 冻结教师参数
    return model, class_names


def evaluate(model, loader, device):
    """返回模型在给定数据集上的准确率。"""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total


# =============================================================================
# 五、主函数
# =============================================================================
if __name__ == "__main__":
    os.makedirs(MODEL_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备：{device}")

    # 1. 加载教师并冻结
    teacher_model, class_names = load_teacher(device)
    num_classes = len(class_names)
    print(f"类别（{num_classes} 类）：{class_names}")

    # 2. 构建训练集（蒸馏训练用）与测试集（评估用）
    train_loader, test_loader, _ = build_dataloaders()

    # 3. 教师基准准确率
    teacher_acc = evaluate(teacher_model, test_loader, device)
    print(f"教师模型在测试集上的准确率：{teacher_acc:.4f} ({teacher_acc*100:.2f}%)")

    # 4. 初始化学生（结构与教师相同）
    student_model = StationeryCNN(num_classes=num_classes).to(device)
    distill_loss_fn = DistillationLoss(temperature=TEMPERATURE, alpha=ALPHA)
    optimizer = optim.Adam(student_model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.8)

    best_test_acc = 0.0
    best_epoch = 0
    print("\n开始知识蒸馏训练...")

    for epoch in range(EPOCHS):
        student_model.train()
        running_loss = 0.0
        total = 0
        bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Distill]", leave=False)
        for images, labels in bar:
            images, labels = images.to(device), labels.to(device)

            with torch.no_grad():
                teacher_logits = teacher_model(images)      # 教师只推理
            student_logits = student_model(images)          # 学生需要梯度

            loss, _, _ = distill_loss_fn(student_logits, teacher_logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = images.size(0)
            running_loss += loss.item() * bs
            total += bs
            bar.set_postfix(loss=f"{running_loss/total:.4f}")

        scheduler.step()                                    # 每 5 epoch 学习率 ×0.8
        avg_loss = running_loss / total
        test_acc = evaluate(student_model, test_loader, device)

        print(f"Epoch {epoch+1}/{EPOCHS} 总结：")
        print(f"  平均训练损失：{avg_loss:.4f}")
        print(f"  学生模型测试准确率：{test_acc:.4f} ({test_acc*100:.2f}%)")
        print(f"  教师模型基准准确率：{teacher_acc:.4f} ({teacher_acc*100:.2f}%)")

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_epoch = epoch + 1
            torch.save({
                "epoch": best_epoch,
                "model_state_dict": student_model.state_dict(),
                "best_test_acc": best_test_acc,
                "class_names": class_names,
                "temperature": TEMPERATURE,
                "alpha": ALPHA,
                "teacher_acc": teacher_acc,
            }, STUDENT_SAVE_PATH)
            print(f"  ✅ 最优模型已保存（测试准确率：{best_test_acc:.4f}）")
        print()

    print("========== 蒸馏训练完成 ==========")
    print(f"最优轮次：第 {best_epoch} epoch")
    print(f"学生最佳测试准确率：{best_test_acc:.4f} ({best_test_acc*100:.2f}%)")
    print(f"教师基准准确率：{teacher_acc:.4f} ({teacher_acc*100:.2f}%)")
    print(f"蒸馏模型保存路径：{STUDENT_SAVE_PATH}")
