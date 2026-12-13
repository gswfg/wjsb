

import os

# 保证从任意目录启动都能找到数据与模型
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from PIL import Image
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")          # 老师代码：不弹窗，只把图保存到文件
import matplotlib.pyplot as plt

# 曲线图中文标题
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

# ==================== 1. 基本配置 ====================
DATA_DIR = "./stationery_images_split"
MODEL_DIR = "./models"
MODEL_NAME = "stationery_classification_model.pth"

IMG_SIZE = 128                 # 老师代码固定 128×128
BATCH_SIZE = 32
EPOCHS = 20                    # 老师代码 20 个 epoch
LEARNING_RATE = 0.001          # 老师代码 Adam lr=0.001
NUM_WORKERS = 0                # Windows 下必须为 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==================== 2. 数据预处理（老师代码：train 增强、test 只缩放） ====================
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(20),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# ==================== 3. 图片加载容错（老师代码的三层防护） ====================
def custom_image_loader(path):
    """自定义加载器：强制转 RGB，打不开就返回 None"""
    try:
        with open(path, "rb") as f:
            img = Image.open(f)
            img = img.convert("RGB")     # 灰度图 / RGBA 统一成 3 通道
            return img
    except (OSError, ValueError, SyntaxError) as e:
        print(f"跳过损坏/无效图片：{path}（{e}）")
        return None


class FilteredDataset(Dataset):
    """过滤掉加载失败（None）的样本后包装成的数据集"""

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


def build_dataset(root_dir, transform):
    """用 DatasetFolder 读目录，再过滤掉损坏图片"""
    raw_dataset = datasets.DatasetFolder(
        root=root_dir,
        loader=custom_image_loader,
        extensions=("jpg", "jpeg", "png", "bmp"),
        transform=None
    )

    samples = []
    targets = []
    for idx in range(len(raw_dataset)):
        sample, target = raw_dataset[idx]
        if sample is not None:
            samples.append(sample)
            targets.append(target)

    print(f"{root_dir}：有效样本 {len(samples)} / {len(raw_dataset)}")
    return FilteredDataset(samples, targets, transform=transform), raw_dataset.classes


# ==================== 4. CNN 模型（老师代码结构，只是改名 StationeryCNN） ====================
class StationeryCNN(nn.Module):
    """
    输入 [3, 128, 128]
    Conv(3→32) → Conv(32→64) → Conv(64→128) → Conv(128→128)，每次后接 ReLU + MaxPool(2)
    Flatten → 128×8×8 = 8192 → Dropout(0.5) → Linear(8192→256) → ReLU → Dropout(0.5) → Linear(256→类别数)
    """

    def __init__(self, num_classes=6):
        super(StationeryCNN, self).__init__()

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
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ==================== 5. 训练 / 评估 ====================
def train_one_epoch(model, train_loader, criterion, optimizer, epoch, epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]", ncols=100)
    for images, labels in pbar:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()      # 1. 清空上批梯度
        loss.backward()            # 2. 反向传播求梯度
        optimizer.step()           # 3. 更新参数

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix(loss=f"{running_loss / total:.4f}", acc=f"{correct / total:.4f}")

    return running_loss / total, correct / total


def evaluate(model, val_loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total


# ==================== 6. 可视化 ====================
def plot_training_history(history, save_path="training_history.png"):
    """左图准确率曲线、右图损失曲线，保存到文件"""
    try:
        epochs = range(1, len(history["train_loss"]) + 1)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(epochs, history["train_acc"], "b-o", label="训练准确率")
        axes[0].plot(epochs, history["test_acc"], "r-s", label="测试准确率")
        axes[0].set_title("准确率曲线")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy")
        axes[0].legend()
        axes[0].grid(True)

        axes[1].plot(epochs, history["train_loss"], "b-o", label="训练损失")
        axes[1].plot(epochs, history["test_loss"], "r-s", label="测试损失")
        axes[1].set_title("损失曲线")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"训练曲线已保存：{save_path}")

    except Exception as error:
        # 画图失败就打印文本表格，不让训练结果丢失
        print(f"绘制训练曲线失败：{error}")
        for i in range(len(history["train_loss"])):
            print(f"Epoch {i + 1}: 训练 {history['train_acc'][i]:.4f} | "
                  f"测试 {history['test_acc'][i]:.4f}")


def predict_sample(model, class_names, test_dir):
    """对测试集的一张图做预测，并保存 prediction_<类别>.png"""
    if not class_names:
        return

    first_class = class_names[0]
    sample_dir = os.path.join(test_dir, first_class)
    if not os.path.isdir(sample_dir):
        return

    candidates = [name for name in os.listdir(sample_dir)
                  if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
    if not candidates:
        return

    # 老师代码里用的是 苹果_1.jpg，这里优先找 类别_1.jpg，找不到就取第一张
    default_name = f"{first_class}_1.jpg"
    sample_name = default_name if default_name in candidates else sorted(candidates)[0]
    sample_path = os.path.join(sample_dir, sample_name)

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    model.eval()
    image = Image.open(sample_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        prob = torch.softmax(outputs, dim=1)
        confidence, pred_idx = torch.max(prob, 1)

    pred_class = class_names[pred_idx.item()]
    confidence = round(confidence.item() * 100, 2)
    print(f"示例预测：{sample_path} → {pred_class}（置信度 {confidence}%）")

    try:
        plt.figure(figsize=(6, 6))
        plt.imshow(image)
        plt.title(f"预测结果：{pred_class}\n置信度：{confidence}%")
        plt.axis("off")
        save_path = f"prediction_{pred_class}.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"预测示例图已保存：{save_path}")
    except Exception as error:
        print(f"保存预测示例图失败：{error}")


# ==================== 7. 主函数 ====================
def main():
    print(f"使用计算设备：{DEVICE}")

    train_dir = os.path.join(DATA_DIR, "train")
    test_dir = os.path.join(DATA_DIR, "test")
    if not os.path.isdir(train_dir) or not os.path.isdir(test_dir):
        print("未找到划分后的数据集目录！请先运行 python 2.split_data.py")
        return

    os.makedirs(MODEL_DIR, exist_ok=True)

    train_dataset, class_names = build_dataset(train_dir, train_transform)
    test_dataset, test_classes = build_dataset(test_dir, val_transform)

    if class_names != test_classes:
        print(f"[警告] 训练集和测试集类别顺序不一致：{class_names} vs {test_classes}")
        return
    if len(train_dataset) == 0 or len(test_dataset) == 0:
        print("训练集或测试集为空，请检查 2.split_data.py 的输出")
        return

    print(f"类别列表：{class_names}")
    print(f"训练集：{len(train_dataset)} 张 | 测试集：{len(test_dataset)} 张")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS)

    model = StationeryCNN(num_classes=len(class_names)).to(DEVICE)
    print("模型结构：")
    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}

    print("开始训练模型...")
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer,
                                                epoch, EPOCHS)
        test_loss, test_acc = evaluate(model, test_loader, criterion)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        print(f"Epoch {epoch} 总结：")
        print(f"训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.4f}")
        print(f"测试损失: {test_loss:.4f} | 测试准确率: {test_acc:.4f}")

    # 最终在测试集上再评估一次
    final_loss, final_acc = evaluate(model, test_loader, criterion)
    correct = int(round(final_acc * len(test_dataset)))
    print(f"测试集最终准确率：{final_acc:.4f} ({correct}/{len(test_dataset)})")

    model_path = os.path.join(MODEL_DIR, MODEL_NAME)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "class_names": class_names,       # ★ 类别名必须一起存
        "final_accuracy": final_acc,
        "epochs": EPOCHS,
        "history": history
    }, model_path)
    print(f"模型已保存为：{model_path}")

    # 带日期的备份（项目 models/ 目录里原本就有这种文件）
    date_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dated_path = os.path.join(MODEL_DIR, f"stationery_classification_model_{date_str}.pth")
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "class_names": class_names,
        "final_accuracy": final_acc,
        "epochs": EPOCHS,
        "history": history
    }, dated_path)
    print(f"带日期备份已保存：{dated_path}")

    plot_training_history(history)
    predict_sample(model, class_names, test_dir)
    print("\n下一步：python 6.distillation_cnn.py（知识蒸馏）")


if __name__ == "__main__":
    main()
