import os

# 保证从任意目录启动都能找到数据与模型
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 预训练权重缓存放项目目录，避免写到用户目录
os.environ.setdefault('TORCH_HOME',
                      os.path.join(os.path.dirname(os.path.abspath(__file__)), '.torch_cache'))

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 3e-4
NUM_WORKERS = 0

MODEL_DIR = './models'
MODEL_PATH = os.path.join(MODEL_DIR, 'resnet18_stationery_model.pth')
SPLIT_DIR = './stationery_images_split'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def custom_image_loader(path):
    try:
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')
    except (OSError, ValueError, UnidentifiedImageError) as e:
        print(f'跳过损坏/无效图片：{path}（{e}）')
        return None


def custom_is_valid_file(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


class FilteredDataset(Dataset):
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


def load_dataset(root_dir, transform, img_size=IMG_SIZE):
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


def get_data_loaders(split_data_dir, img_size=IMG_SIZE, batch_size=BATCH_SIZE):
    train_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    train_dataset = load_dataset(os.path.join(split_data_dir, 'train'),
                                 train_transform, img_size)
    val_dataset = load_dataset(os.path.join(split_data_dir, 'test'),
                               val_transform, img_size)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              drop_last=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)

    return train_loader, val_loader, train_dataset.classes


class StationeryResNet(nn.Module):
    """ResNet18 迁移学习：冻结主干，只训练 layer4 + 全连接层"""

    def __init__(self, num_classes=6, pretrained=True):
        super(StationeryResNet, self).__init__()

        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)

        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.layer4.parameters():
            param.requires_grad = True

        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, x):
        return self.backbone(x)


def train_model(model, train_loader, val_loader, criterion, optimizer,
                device, epochs=EPOCHS):
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    model.to(device)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        train_bar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{epochs} [Train]')
        for images, labels in train_bar:
            if images.shape[1] != 3:
                print(f'\n跳过异常批次，通道数={images.shape[1]}')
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

            train_bar.set_postfix(loss=round(train_loss / train_total, 4),
                                  acc=round(train_correct / train_total, 4))

        avg_train_loss = train_loss / train_total if train_total > 0 else 0
        avg_train_acc = train_correct / train_total if train_total > 0 else 0
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(avg_train_acc)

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

                val_bar.set_postfix(loss=round(loss.item(), 4),
                                    acc=round(val_correct / val_total, 4))

        avg_val_loss = val_loss / val_total if val_total > 0 else 0
        avg_val_acc = val_correct / val_total if val_total > 0 else 0
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(avg_val_acc)

        print(f'\nEpoch {epoch + 1:02d} 总结：')
        print(f'训练损失：{avg_train_loss:.4f} | 训练准确率：{avg_train_acc:.4f}')
        print(f'验证损失：{avg_val_loss:.4f} | 验证准确率：{avg_val_acc:.4f}')

    return history


def plot_history(history, save_path='training_history_resnet18.png'):
    epochs = range(1, len(history['train_loss']) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_acc'], 'b-o', label='训练准确率')
    plt.plot(epochs, history['val_acc'], 'r-s', label='测试准确率')
    plt.title('ResNet18 准确率曲线')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_loss'], 'b-o', label='训练损失')
    plt.plot(epochs, history['val_loss'], 'r-s', label='测试损失')
    plt.title('ResNet18 损失曲线')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def evaluate(model, data_loader, criterion, device):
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


def predict_single_image(model, img_path, img_size=IMG_SIZE, class_names=None, device='cpu'):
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

    return class_names[pred_idx.item()], round(confidence.item() * 100, 2)


if __name__ == '__main__':
    if not os.path.exists(SPLIT_DIR):
        print('未找到划分后的数据集目录！请先运行 2.split_data.py')
        exit()

    os.makedirs(MODEL_DIR, exist_ok=True)

    print(f'使用计算设备：{device}')
    print('\n数据集加载中...')
    train_loader, val_loader, class_names = get_data_loaders(SPLIT_DIR)
    print(f'类别列表：{class_names}')
    print(f'训练集批次：{len(train_loader)} | 测试集批次：{len(val_loader)}')

    model = StationeryResNet(num_classes=len(class_names)).to(device)
    print('\n模型结构：ResNet18（冻结主干，训练 layer4 + fc）')

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.trainable_parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)

    print('\n开始训练 ResNet18...')
    start = time.time()
    history = train_model(model, train_loader, val_loader, criterion, optimizer, device)
    print(f'训练完成，用时 {time.time() - start:.1f} 秒')

    final_loss, final_acc = evaluate(model, val_loader, criterion, device)
    print(f'\n测试集最终准确率：{final_acc:.4f} ({int(final_acc * len(val_loader.dataset))}/{len(val_loader.dataset)})')

    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
        'final_accuracy': final_acc,
        'epochs': EPOCHS,
        'input_size': list(IMG_SIZE),
        'arch': 'resnet18',
        'history': history
    }, MODEL_PATH)
    print(f'ResNet18 模型已保存：{MODEL_PATH}')

    plot_history(history)
    print('训练曲线已保存：training_history_resnet18.png')

    sample_dir = os.path.join(SPLIT_DIR, 'test', class_names[0])
    if os.path.isdir(sample_dir):
        names = sorted(n for n in os.listdir(sample_dir)
                       if n.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')))
        if names:
            pred, conf = predict_single_image(
                model, os.path.join(sample_dir, names[0]),
                class_names=class_names, device=device)
            print(f'示例预测：{pred}（置信度 {conf}%）')
