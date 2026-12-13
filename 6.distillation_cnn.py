import os

# 保证从任意目录启动都能找到数据与模型
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

DATA_DIR = './stationery_images_split'
MODEL_DIR = './models'
TEACHER_MODEL_NAME = 'stationery_classification_model.pth'
STUDENT_MODEL_NAME = 'distilled_stationery_model.pth'

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
NUM_WORKERS = 0

TEMPERATURE = 2
ALPHA = 2.0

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


train_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.RandomRotation(20),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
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


class DistillationLoss(nn.Module):
    """总损失 = alpha * T² * KL(学生软标签 || 教师软标签) + 1.0 * CrossEntropy(学生, 真实标签)"""

    def __init__(self, temperature=10, alpha=0.7):
        super(DistillationLoss, self).__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.kl_div = nn.KLDivLoss(reduction='batchmean')
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, student_logits, teacher_logits, labels):
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)

        soft_loss = self.kl_div(student_soft, teacher_soft) * (self.temperature ** 2)
        hard_loss = self.ce_loss(student_logits, labels)

        total_loss = self.alpha * soft_loss + 1.0 * hard_loss
        return total_loss, soft_loss, hard_loss


def load_teacher_model(model_path, dev):
    checkpoint = torch.load(model_path, map_location=dev)
    class_names = checkpoint.get('class_names', [])
    num_classes = len(class_names)
    if num_classes == 0:
        print('教师模型里没有 class_names，无法确定类别数')
        return None, [], 0

    model = StationeryCNN(num_classes=num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(dev)
    model.eval()
    return model, class_names, num_classes


def evaluate(model, data_loader, criterion):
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


def main():
    print(f'使用计算设备：{device}')

    train_dir = os.path.join(DATA_DIR, 'train')
    test_dir = os.path.join(DATA_DIR, 'test')
    teacher_path = os.path.join(MODEL_DIR, TEACHER_MODEL_NAME)
    student_path = os.path.join(MODEL_DIR, STUDENT_MODEL_NAME)

    if not os.path.isdir(train_dir) or not os.path.isdir(test_dir):
        print('未找到划分后的数据集目录！请先运行 2.split_data.py')
        return
    if not os.path.isfile(teacher_path):
        print(f'未找到教师模型：{teacher_path}')
        print('请先运行 3.train_cnn.py')
        return

    train_dataset = load_dataset(train_dir, train_transform)
    test_dataset = load_dataset(test_dir, val_transform)
    class_names = train_dataset.classes

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              drop_last=True, num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)

    teacher_model, teacher_classes, teacher_num = load_teacher_model(teacher_path, device)
    if teacher_model is None:
        return
    if teacher_classes != class_names:
        print(f'[警告] 教师模型类别 {teacher_classes} 与当前数据集类别 {class_names} 不一致')
        return

    teacher_model.eval()
    for param in teacher_model.parameters():
        param.requires_grad = False

    criterion = nn.CrossEntropyLoss()
    _, teacher_acc = evaluate(teacher_model, test_loader, criterion)
    print(f'教师模型在测试集上的准确率：{teacher_acc:.4f} ({teacher_acc * 100:.2f}%)')

    student_model = StationeryCNN(num_classes=teacher_num).to(device)
    distill_loss_fn = DistillationLoss(temperature=TEMPERATURE, alpha=ALPHA)
    optimizer = optim.Adam(student_model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.8)

    best_test_acc = 0.0

    for epoch in range(EPOCHS):
        student_model.train()
        running_loss = 0.0
        total = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{EPOCHS} [Distill]', ncols=100)
        for images, labels in pbar:
            if images.shape[1] != 3:
                print(f"\n跳过异常批次，通道数={images.shape[1]}")
                continue

            images, labels = images.to(device), labels.to(device)

            with torch.no_grad():
                teacher_logits = teacher_model(images)

            student_logits = student_model(images)
            loss, soft_loss, hard_loss = distill_loss_fn(student_logits, teacher_logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            total += labels.size(0)
            pbar.set_postfix(loss=round(running_loss / total, 4))

        scheduler.step()

        avg_loss = running_loss / total
        _, test_acc = evaluate(student_model, test_loader, criterion)

        print(f'\nEpoch {epoch + 1} 总结：')
        print(f'平均训练损失：{avg_loss:.4f}')
        print(f'学生模型测试准确率：{test_acc:.4f} ({test_acc * 100:.2f}%)')
        print(f'教师模型基准准确率：{teacher_acc:.4f} ({teacher_acc * 100:.2f}%)')

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': student_model.state_dict(),
                'best_test_acc': best_test_acc,
                'class_names': teacher_classes,
                'input_size': list(IMG_SIZE),
                'temperature': TEMPERATURE,
                'alpha': ALPHA,
                'teacher_acc': teacher_acc
            }, student_path)
            print(f'✅ 最优模型已保存（测试准确率：{test_acc:.4f}）')

    print(f'\n蒸馏模型保存路径：{student_path}')
    print(f'最终最优学生模型测试准确率：{best_test_acc:.4f} ({best_test_acc * 100:.2f}%)')


if __name__ == '__main__':
    main()
