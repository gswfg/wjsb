import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
import matplotlib.pyplot as plt

# 设置 matplotlib 支持中文
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
# 无 GUI 环境下只保存图片，不弹窗
plt.switch_backend('Agg')


# ==================== 1. 自定义工具函数 ====================
def custom_image_loader(path):
    """按二进制流读取图片并强制转 RGB，打不开返回 None"""
    try:
        with open(path, 'rb') as f:
            img = Image.open(f)
            img = img.convert('RGB')
            return img
    except (OSError, ValueError, UnidentifiedImageError) as e:
        print(f'跳过损坏/无效图片：{path}（{e}）')
        return None


def custom_is_valid_file(path):
    """检查图片文件是否完整可用"""
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


class FilteredDataset(Dataset):
    """过滤掉无效图片后的数据集"""

    def __init__(self, samples, classes, transform, img_size):
        self.samples = samples
        self.classes = classes
        self.transform = transform
        self.img_size = img_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        image = custom_image_loader(path)
        if image is None:
            image = Image.new('RGB', self.img_size, (0, 0, 0))
        if self.transform is not None:
            image = self.transform(image)
        return image, target


def load_dataset(root_dir, transform, img_size=(128, 128)):
    """用 ImageFolder 读取数据，再用两个自定义函数过滤坏图"""
    dataset = ImageFolder(
        root=root_dir,
        transform=transform,
        loader=custom_image_loader,
        is_valid_file=custom_is_valid_file
    )

    valid_samples = [(path, target) for path, target in dataset.samples
                     if custom_is_valid_file(path)]
    print(f'{root_dir}：有效样本 {len(valid_samples)} / {len(dataset.samples)}')

    return FilteredDataset(valid_samples, dataset.classes, transform, img_size)


# ==================== 2. 数据预处理 ====================
def get_data_loaders(split_data_dir, img_size=(128, 128), batch_size=32):
    """
    加载已划分好的训练/测试集
    :param split_data_dir: 划分后的根目录（./stationery_images_split）
    """
    # 训练集数据增强
    train_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomRotation(20),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # 测试集仅做基础预处理
    val_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    train_dir = os.path.join(split_data_dir, 'train')
    test_dir = os.path.join(split_data_dir, 'test')

    train_dataset = load_dataset(train_dir, train_transform, img_size)
    val_dataset = load_dataset(test_dir, val_transform, img_size)

    class_names = train_dataset.classes

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    return train_loader, val_loader, class_names


# ==================== 3. CNN 模型定义 ====================
class StationeryCNN(nn.Module):
    """四层卷积 + 两层全连接，输入 128×128，输出文具类别"""

    def __init__(self, num_classes=6):
        super(StationeryCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 128->64

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 64->32

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32->16

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 16->8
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


# ==================== 4. 模型训练与评估 ====================
def train_model(model, train_loader, val_loader, criterion,
                optimizer, device, epochs=20):
    """训练模型并记录历史"""
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }

    model.to(device)

    for epoch in range(epochs):
        # ---------- 训练阶段 ----------
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        train_bar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{epochs} [Train]')
        for images, labels in train_bar:
            if images.shape[1] != 3:
                print(f"\n跳过异常批次，通道数={images.shape[1]}")
                continue

            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

            train_bar.set_postfix(
                loss=round(train_loss / train_total, 4),
                acc=round(train_correct / train_total, 4)
            )

        avg_train_loss = train_loss / train_total if train_total > 0 else 0
        avg_train_acc = train_correct / train_total if train_total > 0 else 0
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(avg_train_acc)

        # ---------- 验证阶段 ----------
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f'Epoch {epoch + 1}/{epochs} [Val]')
            for images, labels in val_bar:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

                val_bar.set_postfix(
                    loss=round(loss.item(), 4),
                    acc=round(val_correct / val_total, 4)
                )

        avg_val_loss = val_loss / val_total if val_total > 0 else 0
        avg_val_acc = val_correct / val_total if val_total > 0 else 0
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(avg_val_acc)

        print(f'\nEpoch {epoch + 1:02d} 总结：')
        print(f'训练损失：{avg_train_loss:.4f} | 训练准确率：{avg_train_acc:.4f}')
        print(f'验证损失：{avg_val_loss:.4f} | 验证准确率：{avg_val_acc:.4f}')

    # 可视化训练历史
    try:
        save_path = 'training_history.png'
        plot_history(history, save_path)
        print(f'\n训练历史图表已保存为{save_path}')
    except Exception as e:
        print(f'\n可视化图表生成失败：{str(e)}')

    # 打印训练历史数据
    print('\n训练历史数据：')
    print('Epoch | 训练损失 | 训练准确率 | 测试损失 | 测试准确率')
    print('-' * 50)

    for i in range(len(history['train_loss'])):
        print(
            f'{i + 1:5d} | {history["train_loss"][i]:.4f} | '
            f'{history["train_acc"][i]:.4f} | '
            f'{history["val_loss"][i]:.4f} | '
            f'{history["val_acc"][i]:.4f}'
        )

    return history


def plot_history(history, save_path='training_history.png'):
    """画训练/验证的准确率与损失曲线"""
    epochs = range(1, len(history['train_loss']) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_acc'], 'b-o', label='训练准确率')
    plt.plot(epochs, history['val_acc'], 'r-s', label='测试准确率')
    plt.title('准确率曲线')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_loss'], 'b-o', label='训练损失')
    plt.plot(epochs, history['val_loss'], 'r-s', label='测试损失')
    plt.title('损失曲线')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ==================== 5. 单张图片预测 ====================
def predict_single_image(model, img_path, img_size=(128, 128),
                         class_names=None, device='cpu'):
    """预测单张文具图片，返回 (类别, 置信度百分比)"""
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    img = custom_image_loader(img_path)
    if img is None:
        print('图片加载失败（损坏/格式错误）！')
        return None, 0.0

    img_tensor = transform(img).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        outputs = model(img_tensor)
        prob = torch.softmax(outputs, dim=1)
        confidence, pred_idx = torch.max(prob, 1)

    pred_class = class_names[pred_idx.item()]
    confidence = round(confidence.item() * 100, 2)

    return pred_class, confidence


def evaluate(model, data_loader, criterion, device):
    """在整个数据集上计算平均损失与准确率"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


# ==================== 主执行流程 ====================
if __name__ == '__main__':
    # 检查划分后的数据集目录是否存在
    split_data_dir = './stationery_images_split'
    model_dir = './models'

    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    model_path = os.path.join(model_dir, 'stationery_classification_model.pth')
    print(f'\n模型保存路径：{model_path}')

    if not os.path.exists(split_data_dir):
        print('未找到划分后的数据集目录！请先运行 2.split_data.py 生成训练/测试集')
        exit()

    # 步骤 1：构建数据加载器
    train_loader, val_loader, class_names = get_data_loaders(
        split_data_dir,
        batch_size=32
    )

    print('\n数据集加载完成')
    print(f'类别列表：{class_names}')
    print(
        f'训练集批次：{len(train_loader)} | '
        f'测试集批次：{len(val_loader)}'
    )

    # 步骤 2：初始化模型、损失函数和优化器
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n使用计算设备：{device}')

    model = StationeryCNN(num_classes=len(class_names)).to(device)
    print('\n模型结构：')
    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 20

    # 步骤 3：训练
    print('\n开始训练模型...')
    history = train_model(
        model, train_loader, val_loader, criterion,
        optimizer, device, epochs=epochs
    )

    # 步骤 4：最终评估
    final_loss, final_acc = evaluate(model, val_loader, criterion, device)
    correct = int(round(final_acc * len(val_loader.dataset)))
    print(f'\n测试集最终准确率：{final_acc:.4f} ({correct}/{len(val_loader.dataset)})')

    # 步骤 5：保存模型
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'class_names': class_names,
        'final_accuracy': final_acc,
        'epochs': epochs,
        'history': history
    }, model_path)
    print(f'模型已保存为：{model_path}')

    # 另存一份带日期的备份
    dated_path = os.path.join(
        model_dir,
        'stationery_classification_model_' + time.strftime('%Y%m%d') + '.pth'
    )
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'class_names': class_names,
        'final_accuracy': final_acc,
        'epochs': epochs,
        'history': history
    }, dated_path)
    print(f'带日期备份已保存：{dated_path}')

    # 步骤 6：单张图片预测示例
    test_dir = os.path.join(split_data_dir, 'test')
    sample_class = class_names[0]
    sample_dir = os.path.join(test_dir, sample_class)
    sample_names = [n for n in os.listdir(sample_dir)
                    if n.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    if sample_names:
        sample_path = os.path.join(sample_dir, sorted(sample_names)[0])
        pred_class, confidence = predict_single_image(
            model, sample_path, class_names=class_names, device=device
        )
        print(f'示例预测：{sample_path} → {pred_class}（置信度 {confidence}%）')

        try:
            image = Image.open(sample_path).convert('RGB')
            plt.figure(figsize=(6, 6))
            plt.imshow(image)
            plt.title(f'预测结果：{pred_class}\n置信度：{confidence}%')
            plt.axis('off')
            save_path = f'prediction_{pred_class}.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f'预测示例图已保存：{save_path}')
        except Exception as e:
            print(f'保存预测示例图失败：{e}')
