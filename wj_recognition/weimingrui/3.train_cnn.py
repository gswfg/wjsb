# -*- coding: utf-8 -*-
"""
=============================================================================
③ CNN 模型训练与评估脚本（StationeryCNN）
=============================================================================
对应原水果项目 3.train_cnn.py。

从 ./stationery_images_split/ 读取数据，训练 StationeryCNN（结构与 FruitCNN 相同），
Adam(lr=0.001) 训练 20 个 epoch，自动保存最佳模型到 models/，绘制训练曲线，
并在测试集示例图上做单张预测。

输出：
    models/stationery_classification_model.pth   # 教师模型（界面默认读取）
    training_history.png                          # 准确率 + 损失曲线
    prediction_<类别>.png                         # 示例预测可视化

运行：python 3.train_cnn.py
=============================================================================
"""

import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.datasets import DatasetFolder
from PIL import Image
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")                               # 不开窗口，只保存图片
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------------- 全局配置 ----------------------
DATA_ROOT = "./stationery_images_split"
MODEL_DIR = "./models"
MODEL_PATH = os.path.join(MODEL_DIR, "stationery_classification_model.pth")
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20
LR = 0.001
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# =============================================================================
# 一、自定义模型 StationeryCNN（每个脚本各带一份，保证单文件独立运行）
# =============================================================================
class StationeryCNN(nn.Module):
    """
    4 层卷积 + 2 层全连接的分类网络。
    输入 [3,128,128] -> 特征图 128@8x8 -> 展平 128*8*8 -> 输出 num_classes 个 logits。
    """

    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                        # 128 -> 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                        # 64 -> 32
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                        # 32 -> 16
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                        # 16 -> 8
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
        x = self.classifier(x)
        return x


# =============================================================================
# 二、数据加载（三层容错）
# =============================================================================
def custom_image_loader(path):
    """按二进制流读图、强制转 RGB、verify 校验；坏图返回 None。"""
    try:
        with open(path, "rb") as f:
            Image.open(f).verify()                  # 校验文件头，不解码像素
        with open(path, "rb") as f:
            return Image.open(f).convert("RGB")
    except Exception as e:
        print(f"  跳过损坏/无效图片：{path}（{e}）")
        return None


class FilteredDataset(Dataset):
    """过滤掉 loader 返回 None 的坏样本，transform 在取样本时执行。"""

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
    """构建训练集（带增强）/ 测试集（仅标准化）DataLoader，返回类别名。"""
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
    class_names = raw_train.classes                 # 按文件夹 Unicode 排序

    def filter(raw, transform, name):
        samples, targets = [], []
        for idx in range(len(raw)):
            sample, target = raw[idx]
            if sample is not None:
                samples.append(sample)
                targets.append(target)
        print(f"{name}：原始 {len(raw)} 张，有效 {len(samples)} 张")
        if not samples:
            raise RuntimeError(f"{name} 中没有有效图片！")
        return FilteredDataset(samples, targets, transform)

    train_ds = filter(raw_train, train_transform, "训练集")
    test_ds = filter(raw_test, test_transform, "测试集")

    # Windows 下 num_workers 必须为 0
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=True)
    return train_loader, test_loader, class_names


# =============================================================================
# 三、训练与评估
# =============================================================================
def train(model, train_loader, test_loader, criterion, optimizer, device, epochs):
    """完整训练循环，记录历史并返回（模型, history, 最佳测试准确率）。"""
    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    best_acc = 0.0
    best_state = None                               # 保存验证准确率最高时的权重副本

    print("开始训练模型...")
    for epoch in range(epochs):
        # ---------- 训练阶段 ----------
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]", leave=False)
        for images, labels in bar:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()                   # 1. 清空梯度
            loss.backward()                         # 2. 反向传播
            optimizer.step()                        # 3. 更新参数

            bs = images.size(0)
            running_loss += loss.item() * bs        # 按样本数加权累加
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += bs
            bar.set_postfix(loss=f"{running_loss/total:.4f}", acc=f"{correct/total:.4f}")

        train_loss = running_loss / total
        train_acc = correct / total

        # ---------- 测试阶段 ----------
        model.eval()
        test_loss_sum, test_correct, test_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                bs = images.size(0)
                test_loss_sum += loss.item() * bs
                _, preds = torch.max(outputs, 1)
                test_correct += (preds == labels).sum().item()
                test_total += bs
        test_loss = test_loss_sum / test_total
        test_acc = test_correct / test_total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        print(f"Epoch {epoch+1}/{epochs} 总结：")
        print(f"  训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.4f}")
        print(f"  测试损失: {test_loss:.4f} | 测试准确率: {test_acc:.4f}")

        # 记录测试准确率最高的模型权重（深拷贝到 CPU，避免后续覆盖）
        if test_acc > best_acc:
            best_acc = test_acc
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        print()

    # 训练结束后把最优权重载回模型，确保 checkpoint 与 best_acc 一致
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_acc


def plot_history(history):
    """绘制准确率与损失曲线到 training_history.png（含 try/except 兜底）。"""
    epochs = range(1, len(history["train_loss"]) + 1)
    try:
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(epochs, history["train_acc"], "o-", label="训练准确率")
        plt.plot(epochs, history["test_acc"], "s-", label="测试准确率")
        plt.title("训练 / 测试准确率")
        plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(); plt.grid(True, linestyle="--", alpha=0.5)

        plt.subplot(1, 2, 2)
        plt.plot(epochs, history["train_loss"], "o-", label="训练损失")
        plt.plot(epochs, history["test_loss"], "s-", label="测试损失")
        plt.title("训练 / 测试损失")
        plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        plt.savefig("training_history.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("训练曲线已保存：training_history.png")
    except Exception as e:
        print(f"[警告] 绘制训练曲线失败：{e}")


def save_checkpoint(model, optimizer, class_names, final_acc, history):
    """按原项目格式保存完整 checkpoint（含 class_names，推理界面依赖它）。"""
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "class_names": class_names,
        "final_accuracy": final_acc,
        "epochs": EPOCHS,
        "history": history,
    }, MODEL_PATH)
    print(f"模型已保存为：{MODEL_PATH}")


def predict_and_visualize(model, class_names, device):
    """在测试集找一张示例图做预测，把结果画成 prediction_<类别>.png。"""
    test_root = os.path.join(DATA_ROOT, "test")
    sample_path = None
    for root, _, files in os.walk(test_root):
        for name in files:
            if os.path.splitext(name)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                sample_path = os.path.join(root, name)
                break
        if sample_path:
            break
    if not sample_path:
        print("未找到示例图片，跳过预测可视化。")
        return

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    image = Image.open(sample_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        outputs = model(tensor)
        prob = torch.softmax(outputs, dim=1)
        confidence, idx = torch.max(prob, 1)
    pred_name = class_names[idx.item()]
    print(f"示例预测：{os.path.basename(sample_path)} -> {pred_name} "
          f"({confidence.item()*100:.2f}%)")

    try:
        plt.figure(figsize=(6, 6))
        plt.imshow(image)
        plt.title(f"预测结果：{pred_name}  {confidence.item()*100:.2f}%")
        plt.axis("off")
        plt.savefig(f"prediction_{pred_name}.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"预测结果已保存：prediction_{pred_name}.png")
    except Exception as e:
        print(f"[警告] 保存预测图失败：{e}")


# =============================================================================
# 四、主函数
# =============================================================================
if __name__ == "__main__":
    os.makedirs(MODEL_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备：{device}")

    train_loader, test_loader, class_names = build_dataloaders()
    print(f"共 {len(class_names)} 个类别：{class_names}")

    model = StationeryCNN(num_classes=len(class_names)).to(device)
    print("模型结构：")
    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    model, history, best_acc = train(model, train_loader, test_loader,
                                     criterion, optimizer, device, EPOCHS)

    plot_history(history)
    save_checkpoint(model, optimizer, class_names, best_acc, history)

    # 此时 model 已是最优权重，直接用于示例预测
    predict_and_visualize(model, class_names, device)

    print(f"\n测试集最终（最佳）准确率：{best_acc:.4f} ({best_acc*100:.2f}%)")
