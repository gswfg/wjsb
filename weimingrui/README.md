# 文具识别系统（Stationery Recognition）

基于 PyTorch 的完整图像分类工程流水线，以"文具识别"为载体，结构与原水果识别项目完全一致，包含 **7 个板块（脚本）**，另附多模型对比实验与 Web 版本。识别 5 类文具：**钢笔、笔记本、橡皮、尺子、剪刀**。

> **模型现状（老师要求用 ResNet18）**：系统默认模型为 **ResNet18（ImageNet 预训练微调），测试准确率 83.48%**。
> `8.model_compare.py` 对三个模型做了公平对比：ResNet18 83.48% > AlexNet 77.39% > 自研小 CNN 47.83%。

## 七大板块

| 序号 | 脚本 | 功能 | 输入 | 输出 |
|---|---|---|---|---|
| ① | `1.data_download.py` | 百度图片爬虫，按类别下载图片 | 5 个文具关键词 | `stationery_images/` |
| ② | `2.split_data.py` | 按类别 8:2 划分训练/测试集 | `stationery_images/` | `stationery_images_split/` |
| ③ | `3.train_cnn.py` | 训练 StationeryCNN（教师） | `stationery_images_split/` | `models/stationery_classification_model.pth`、`training_history.png` |
| ④ | `4.classifier_ui.py` | 登录 + 选图 + 预测界面 | 教师模型 | 界面显示类别与置信度 |
| ⑤ | `5.classifier_camera_ui.py` | 摄像头实时预览 + 拍照预测 | 摄像头、教师模型 | 界面结果 |
| ⑥ | `6.distillation_cnn.py` | 知识蒸馏训练学生模型 | 教师模型 + 数据集 | `models/distilled_stationery_model.pth` |
| ⑦ | `7.distillation_predictor.py` | 教师/学生/集成三种模式预测界面 | 两个模型 + 图片/摄像头 | 界面结果、集成准确率 |

### 附加脚本

| 脚本 | 功能 | 输出 |
|---|---|---|
| `8.model_compare.py` | 三模型对比训练（ResNet18 / AlexNet / StationeryCNN） | `models/compare/` 各模型权重、`comparison_chart.png`、`report.txt` |
| `model_loader.py` | 通用模型加载器，按 checkpoint 架构自动还原（Web/GUI/蒸馏共用） | — |
| `web_app.py` | Web 版（用户/管理员、注册、识别记录、纠错反馈、个人中心、改密码、CSV 导出、后台） | `http://127.0.0.1:8000` |
| `clean_images.py` | 图片清洗（文字密度检测，剔除广告图） | 原地清理 |

## 目录结构

```
文具识别系统/
├── 1.data_download.py
├── 2.split_data.py
├── 3.train_cnn.py
├── 4.classifier_ui.py
├── 5.classifier_camera_ui.py
├── 6.distillation_cnn.py
├── 8.model_compare.py            # 附加：三模型对比训练
├── model_loader.py               # 附加：通用模型加载器
├── web_app.py                    # 附加：Web 版本
├── user_info.txt                 # 登录账号（admin/123456、user/123456）
├── requirements.txt
├── stationery_images/            # ① 生成：原始数据，按类别分文件夹
├── stationery_images_split/      # ② 生成：train/{类别}/ 与 test/{类别}/
├── models/                       # ③⑥⑧ 生成：教师/学生/对比模型
│   ├── stationery_classification_model.pth      # 系统默认模型（当前=ResNet18）
│   ├── stationery_classification_model_cnn_backup.pth  # 旧小 CNN 备份
│   ├── distilled_stationery_model.pth
│   └── compare/                  # ⑧ 生成：三模型最佳权重 + report
├── comparison_chart.png          # ⑧ 生成：模型准确率对比图
├── training_history.png          # ③ 生成：训练曲线
├── prediction_<类别>.png          # ③ 生成：示例预测图
├── recognition_history.json      # Web 生成：识别记录（持久化）
└── feedback.json                 # Web 生成：纠错反馈（持久化）
```

## 环境准备

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install opencv-python pillow numpy matplotlib requests tqdm
```

有 NVIDIA 显卡时按 pytorch.org 选择对应 CUDA 版本安装命令，代码会自动检测并使用 GPU，否则回退 CPU。

## 完整运行步骤

所有脚本必须在本目录（`文具识别系统/`）下运行，因为全部使用相对路径。

```powershell
# 1. 采集图片（约 5 类 × 150 张）
python 1.data_download.py

# 2. 划分训练集/测试集（8:2）
python 2.split_data.py

# 3. 三模型对比训练（ResNet18/AlexNet/StationeryCNN）→ models/compare/ + 对比图
#    老师指定用 ResNet18；结果最优模型已自动部署为系统默认
python 8.model_compare.py --epochs 15

#    （可选）只训练自研小 CNN 基线：python 3.train_cnn.py

# 4. 图片分类界面（登录 admin/123456，当前用 ResNet18）
python 4.classifier_ui.py

# 5. 摄像头版分类界面
python 5.classifier_camera_ui.py

# 6. 知识蒸馏 -> models/distilled_stationery_model.pth
python 6.distillation_cnn.py

# 7. 集成预测界面（教师/学生/集成，教师现为 ResNet18）
python 7.distillation_predictor.py

# Web 版本（用户/管理员、注册、识别记录、纠错反馈、后台管理）
python web_app.py   # 浏览器打开 http://127.0.0.1:8000
```

## 多模型对比结果

在 `452 训练 / 115 测试`、统一 128×128 与增强策略下，各训练 15 轮（CPU）：

| 模型 | 方式 | 最佳测试准确率 |
|---|---|---|
| **ResNet18** | ImageNet 预训练微调（老师指定，**系统默认**） | **83.48%** |
| AlexNet | ImageNet 预训练微调 | 77.39% |
| StationeryCNN | 自研小 CNN，从零训练 | 47.83% |

结论：预训练迁移学习对小数据集提升显著，ResNet18 最优，已部署为 Web/GUI/蒸馏教师统一使用。详见 `models/compare/report.txt` 与 `comparison_chart.png`。

## 关键约定（与原项目一致）

1. **输入统一 128×128**，归一化用 ImageNet 的 `mean=[0.485,0.456,0.406]`、`std=[0.229,0.224,0.225]`，训练/测试/推理三处完全一致。
2. **三种模型**：`StationeryCNN`（4 层卷积小网络，从零训练）、`AlexNet`、`ResNet18`（后两者 ImageNet 预训练微调）。当前系统默认 **ResNet18**。
3. **通用加载器 `model_loader.py`**：checkpoint 里存了 `model_name` 字段，Web / ④ / ⑤ / ⑥ / ⑦ 统一调用 `load_checkpoint()` 按架构还原模型，**无需再手动同步模型定义**。`weights=None` 构建架构，权重完全来自本地文件，不联网。
4. **模型统一放 `models/`**，默认文件名 `stationery_classification_model.pth`（当前内容=ResNet18）；各对比模型在 `models/compare/`。旧小 CNN 备份为 `stationery_classification_model_cnn_backup.pth`。
5. **类别名随模型一起保存**（checkpoint 里的 `class_names`），顺序由文件夹名 Unicode 排序决定，推理时索引才不会错位。
6. **Windows 兼容**：`num_workers=0`、`pin_memory=True`、matplotlib `Agg` 后端 + 中文字体、PIL 按二进制流读图（中文路径可用）、GUI 控件只在主线程更新。

## 默认账号

```
admin / 123456
user  / 123456
```
