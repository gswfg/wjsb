# -*- coding: utf-8 -*-
"""
=============================================================================
⑧ 多模型对比实验（老师要求：ResNet18 + 至少两个模型对比；补充 ResNet50 两组）
=============================================================================
对比 5 个模型在同一份文具数据集上的表现：
    1) StationeryCNN       —— 自研小 CNN，从零训练（基线）
    2) AlexNet             —— ImageNet 预训练迁移学习
    3) ResNet18            —— ImageNet 预训练迁移学习（老师指定）
    4) ResNet50(从零)      —— ResNet50 随机初始化，从零训练
    5) ResNet50(微调)      —— ResNet50 ImageNet 预训练，基于本数据微调

统一数据划分 / 增强 / 训练循环 / 评估口径，保证公平对比。
每个模型保存最佳权重到 models/compare/，并输出：
    comparison_chart.png     # 测试准确率柱状图 + 各模型测试曲线对比
    models/compare/report.json + report.txt   # 汇总对比表

运行：
    python 8.model_compare.py
    python 8.model_compare.py --epochs 10 --models resnet18 alexnet
    python 8.model_compare.py --models resnet50_scratch resnet50_finetune
=============================================================================
"""

import os
import json
import time
import argparse
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.datasets import DatasetFolder
from PIL import Image
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

from torchvision.models import (
    resnet18, ResNet18_Weights,
    resnet50, ResNet50_Weights,
    alexnet, AlexNet_Weights,
)

# ------------------------------ 全局配置 ------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(BASE_DIR, "stationery6_split")
MODEL_DIR = os.path.join(BASE_DIR, "models", "v6")
CHART_PATH = os.path.join(BASE_DIR, "comparison_chart_6class.png")
IMG_SIZE = 128
BATCH_SIZE = 32
DEFAULT_EPOCHS = 15
LR_SCRATCH = 1e-3       # 从零训练学习率
LR_FINETUNE = 1e-4      # 迁移微调学习率
PATIENCE = 5            # 早停耐心
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
MODEL_ORDER = ["stationery_cnn", "alexnet", "resnet18",
               "resnet50_scratch", "resnet50_finetune"]
MODEL_LABEL = {
    "stationery_cnn": "StationeryCNN(从零)",
    "alexnet": "AlexNet(预训练微调)",
    "resnet18": "ResNet18(预训练微调)",
    "resnet50_scratch": "ResNet50(从零)",
    "resnet50_finetune": "ResNet50(预训练微调)",
}


# =============================================================================
# 一、模型定义
# =============================================================================
class StationeryCNN(nn.Module):
    """自研 4 层卷积小网络，作为从零训练的基线。"""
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


def build_model(name, num_classes):
    """按名称构建模型；预训练模型自动下载/读取 ImageNet 权重并替换分类头。"""
    if name == "stationery_cnn":
        return StationeryCNN(num_classes), LR_SCRATCH

    if name == "alexnet":
        weights = AlexNet_Weights.DEFAULT
        model = alexnet(weights=weights)
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, num_classes)
        return model, LR_FINETUNE

    if name == "resnet18":
        weights = ResNet18_Weights.DEFAULT
        model = resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model, LR_FINETUNE

    if name == "resnet50_scratch":
        model = resnet50(weights=None)          # 从零训练：随机初始化，不下载权重
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model, LR_SCRATCH

    if name == "resnet50_finetune":
        weights = ResNet50_Weights.DEFAULT
        model = resnet50(weights=weights)       # 微调：加载 ImageNet 权重
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model, LR_FINETUNE

    raise ValueError(f"未知模型：{name}")


# =============================================================================
# 二、数据加载（三层容错，与其他脚本保持一致）
# =============================================================================
def custom_image_loader(path):
    try:
        with open(path, "rb") as f:
            Image.open(f).verify()
        with open(path, "rb") as f:
            return Image.open(f).convert("RGB")
    except Exception as e:
        print(f"  跳过损坏图片：{os.path.basename(path)}（{e}）")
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


def build_dataloaders():
    train_dir = os.path.join(DATA_ROOT, "train")
    test_dir = os.path.join(DATA_ROOT, "test")
    if not (os.path.isdir(train_dir) and os.path.isdir(test_dir)):
        print("未找到划分数据集！请先运行 2.split_data.py")
        raise SystemExit(1)

    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    exts = (".jpg", ".jpeg", ".png", ".bmp")
    raw_train = DatasetFolder(train_dir, loader=custom_image_loader, extensions=exts)
    raw_test = DatasetFolder(test_dir, loader=custom_image_loader, extensions=exts)
    class_names = raw_train.classes

    def filter(raw, tf, name):
        samples, targets = [], []
        for i in range(len(raw)):
            img, tgt = raw[i]
            if img is not None:
                samples.append(img)
                targets.append(tgt)
        print(f"  {name}：原始 {len(raw)} 张，有效 {len(samples)} 张")
        if not samples:
            raise RuntimeError(f"{name} 无有效图片")
        return FilteredDataset(samples, targets, tf)

    train_ds = filter(raw_train, train_tf, "训练集")
    test_ds = filter(raw_test, test_tf, "测试集")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=True)
    return train_loader, test_loader, class_names


# =============================================================================
# 三、训练与评估
# =============================================================================
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss_sum += criterion(outputs, labels).item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += images.size(0)
    return loss_sum / total, correct / total


def train_model(name, model, lr, train_loader, test_loader, device, epochs):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min",
                                                     factor=0.5, patience=2)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    best_acc, best_loss, best_state, best_epoch = 0.0, float("inf"), None, 0
    no_improve = 0
    t0 = time.time()

    print(f"\n{'='*60}\n开始训练：{MODEL_LABEL[name]}  (lr={lr})\n{'='*60}")
    for epoch in range(epochs):
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        bar = tqdm(train_loader, desc=f"[{name}] E{epoch+1}/{epochs}", leave=False)
        for images, labels in bar:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            bs = images.size(0)
            run_loss += loss.item() * bs
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += bs
            bar.set_postfix(loss=f"{run_loss/total:.4f}", acc=f"{correct/total:.4f}")

        train_loss, train_acc = run_loss / total, correct / total
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step(test_loss)
        for k, v in (("train_loss", train_loss), ("train_acc", train_acc),
                     ("test_loss", test_loss), ("test_acc", test_acc)):
            history[k].append(v)
        print(f"E{epoch+1}/{epochs}  训练 {train_acc:.4f}/{train_loss:.4f}  "
              f"测试 {test_acc:.4f}/{test_loss:.4f}")

        if test_acc > best_acc or (test_acc == best_acc and test_loss < best_loss):
            best_acc, best_loss, best_epoch = test_acc, test_loss, epoch + 1
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"早停：连续 {PATIENCE} 轮未提升，停止于第 {epoch+1} 轮")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    cost = time.time() - t0
    print(f"完成：{MODEL_LABEL[name]}  最佳测试准确率 {best_acc:.4f} "
          f"({best_acc*100:.2f}%)  第 {best_epoch} 轮  耗时 {cost:.1f}s")
    return model, history, best_acc, best_epoch, cost


def save_checkpoint(name, model, history, best_acc, best_epoch, cost, class_names):
    path = os.path.join(MODEL_DIR, f"{name}_best.pth")
    torch.save({
        "model_name": name,
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "best_accuracy": best_acc,
        "best_epoch": best_epoch,
        "history": history,
        "img_size": IMG_SIZE,
        "seconds": cost,
    }, path)
    print(f"权重已保存：{path}")
    return path


# =============================================================================
# 四、对比可视化与报告
# =============================================================================
def plot_comparison(results):
    labels = [MODEL_LABEL[n] for n, r in results.items()]
    accs = [r["best_accuracy"] * 100 for n, r in results.items()]
    colors = ["#8aa0b8", "#4e79a7", "#e15759", "#76b7b2", "#f28e2b"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 左：最佳测试准确率柱状图
    bars = axes[0].bar(range(len(labels)), accs, color=colors[:len(labels)])
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels, fontsize=8, rotation=12, ha="right")
    axes[0].set_ylabel("测试准确率 (%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("各模型最佳测试准确率对比")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    for bar, acc in zip(bars, accs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, acc + 1.5,
                     f"{acc:.2f}%", ha="center", fontsize=10, fontweight="bold")

    # 右：测试准确率随 epoch 变化曲线
    for i, (name, r) in enumerate(results.items()):
        axes[1].plot(range(1, len(r["history"]["test_acc"]) + 1),
                     [a * 100 for a in r["history"]["test_acc"]],
                     "o-", color=colors[i], label=MODEL_LABEL[name], markersize=4)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("测试准确率 (%)")
    axes[1].set_title("测试准确率收敛曲线")
    axes[1].legend(fontsize=9)
    axes[1].grid(linestyle="--", alpha=0.5)

    plt.tight_layout()
    out = CHART_PATH
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"对比图已保存：{out}")
    return out


def write_report(results, class_names):
    report = {
        "note": "老师要求：ResNet18 + 至少两个模型对比；补充 ResNet50 从零训练与预训练微调",
        "dataset": {"train": "见 2.split_data.py", "classes": class_names,
                    "img_size": IMG_SIZE},
        "models": {},
    }
    lines = []
    lines.append("=" * 70)
    lines.append("文具识别系统 —— 多模型对比实验报告")
    lines.append("=" * 70)
    lines.append(f"{'模型':<26}{'最佳测试准确率':>16}{'轮次':>8}{'耗时(s)':>10}")
    lines.append("-" * 70)
    for name, r in results.items():
        acc = r["best_accuracy"] * 100
        lines.append(f"{MODEL_LABEL[name]:<24}{acc:>16.2f}%{r['best_epoch']:>8}"
                     f"{r['seconds']:>10.1f}")
        report["models"][name] = {
            "label": MODEL_LABEL[name],
            "best_accuracy": r["best_accuracy"],
            "best_epoch": r["best_epoch"],
            "seconds": r["seconds"],
            "final_test_acc": r["history"]["test_acc"][-1],
        }
    best = max(results.items(), key=lambda kv: kv[1]["best_accuracy"])
    lines.append("-" * 70)
    lines.append(f"最优模型：{MODEL_LABEL[best[0]]}  "
                 f"{best[1]['best_accuracy']*100:.2f}%")
    lines.append("=" * 70)
    text = "\n".join(lines)

    with open(os.path.join(MODEL_DIR, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(os.path.join(MODEL_DIR, "report.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)


# =============================================================================
# 五、主函数
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="文具识别多模型对比实验")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="每个模型的训练轮数")
    parser.add_argument("--models", nargs="+", default=MODEL_ORDER,
                        choices=MODEL_ORDER, help="要训练的模型")
    args = parser.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    os.makedirs(MODEL_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备：{device}   输入尺寸：{IMG_SIZE}   轮数：{args.epochs}")

    train_loader, test_loader, class_names = build_dataloaders()
    print(f"类别({len(class_names)})：{class_names}")

    results = {}
    for name in args.models:
        model, lr = build_model(name, len(class_names))
        model, history, best_acc, best_epoch, cost = train_model(
            name, model, lr, train_loader, test_loader, device, args.epochs)
        save_checkpoint(name, model, history, best_acc, best_epoch, cost, class_names)
        results[name] = {"history": history, "best_accuracy": best_acc,
                         "best_epoch": best_epoch, "seconds": cost}

    plot_comparison(results)
    write_report(results, class_names)


if __name__ == "__main__":
    main()
