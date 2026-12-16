# weimingrui 分支版本说明

本目录是小组成员 weimingrui 独立维护的版本，**不改动仓库根目录其他人（gswfg）的任何文件**。

## 本版本特点

在小组共用代码基础上，完成了老师要求的 **ResNet18 多模型对比实验**，并把最优模型接入全部推理端。

### 1. 三模型对比（`8.model_compare.py`）

| 模型 | 方式 | 最佳测试准确率 |
|---|---|---|
| **ResNet18** | ImageNet 预训练微调（老师指定，**系统默认**） | **83.48%** |
| AlexNet | ImageNet 预训练微调 | 77.39% |
| StationeryCNN | 自研小 CNN，从零训练 | 47.83% |

- 数据：452 训练 / 115 测试，统一 128×128、ImageNet normalize
- 输出：`models/compare/report.txt`、`comparison_chart.png`（准确率柱状图 + 收敛曲线）

### 2. 通用模型加载器（`model_loader.py`）

新建 `model_loader.py`，按 checkpoint 内的 `model_name` 字段自动还原架构（ResNet18/AlexNet/StationeryCNN），`weights=None` 不联网。Web、GUI(④⑤)、蒸馏(⑥⑦)全部改用它——换模型不再需要手动同步多份模型定义。

### 3. 默认模型部署

最优 ResNet18 权重部署为 `models/stationery_classification_model.pth`（本目录未包含 .pth 大文件，运行前请用 `8.model_compare.py` 训练生成，或从小组共享处获取）。原小 CNN 备份为 `stationery_classification_model_cnn_backup.pth`。

### 4. Web 版本（`web_app.py`）

带用户登录/注册、管理员后台、识别记录、纠错反馈、个人中心、改密码、CSV 导出、JSON 持久化。`/api/info` 与管理后台展示当前模型架构（resnet18）。账号：admin/123456、user/123456。

## 运行

所有脚本需在本目录下运行（使用相对路径）。详见 `README.md`。
PyQt5 版本界面请使用仓库根目录其他人维护的 `8.pyqt5_classifier.py`；本目录 GUI 为 tkinter 版。

## 未上传内容

按仓库约定，以下大文件不纳入版本控制，请用脚本重新生成：
- `*.pth` 模型权重（AlexNet 228MB 超过 GitHub 100MB 单文件上限）
- `stationery_images*/` 图片数据集
- 各种训练日志 `.log` / `train_log*.txt`
