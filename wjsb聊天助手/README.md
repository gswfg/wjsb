# Web 文具识别聊天助手（wjsb聊天助手）

基于 PyTorch + Python 标准库 http.server 的**聊天式**文具识别 Web 应用。
登录后上传图片识别，或输入文字提问，助手返回结构化 JSON 结果。

## 识别类别（仅 6 类）

| 类别 | 判定 |
|---|---|
| 订书机 | 文具 |
| 笔 | 文具 |
| 本子 | 文具 |
| 尺子 | 文具 |
| 橡皮 | 文具 |
| 杯子 | **非文具**（干扰项） |

识别规则：只使用以上 6 类；图中多物体逐条判定；不猜测不存在的物体；
模糊/无法辨认时固定输出「无法识别，请上传清晰、主体明确的图片」；
纯文字问答只回答与本项目及这 6 类相关的问题。

## 快速运行

```bash
# 1. 安装依赖
pip install torch torchvision pillow numpy requests

# 2. 启动 Web 服务（默认 8000 端口）
python web_app.py
# 浏览器打开 http://127.0.0.1:8000
```

测试账号：
- 管理员：`admin / 123456`（含管理后台）
- 普通用户：`user / 123456`

Windows 用户可直接双击 `启动项目.bat` 选菜单项。

## Web 功能

- 聊天式交互：上传图片 / 摄像头拍照 / 文字提问
- 识别结果 JSON 结构化：`type=recognition`，`items[{name, is_stationery, note}]`
- 文字问答：`type=qa`，`related / answer / message`
- 用户端：注册、登录、识别记录、纠错反馈、个人中心、改密码、CSV 导出
- 管理员端：用户管理、全部识别记录、6 类统计、数据集图片数量、纠错反馈处理

### API 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/info` | 模型信息、6 类类别 |
| POST | `/api/chat` | **核心**：有图片则识别，无图片则文字问答 |
| POST | `/api/login` `/api/register` `/api/logout` | 账号 |
| GET | `/api/history` | 识别记录 |
| GET | `/api/export` | 导出 CSV |
| GET | `/api/admin/stats` | 管理员统计 |

## 模型对比结果

在 6 类数据集（训练 548 / 测试 139）上的对比（`models/v6/report.txt`）：

| 模型 | 测试准确率 |
|---|---|
| ResNet18（ImageNet 预训练微调） | **87.77%** |
| ResNet50（ImageNet 预训练微调） | **87.77%** |
| AlexNet（ImageNet 预训练微调） | 70.50% |

Web 默认加载 ResNet18（`models/v6/resnet18_best.pth`）。
仓库内含 ResNet18、ResNet50 两个权重；AlexNet 权重 218MB 超过 GitHub 单文件 100MB 限制未上传，
可用 `13.train_6class.py --models alexnet` 重新训练生成。

## 6 类数据流水线

```bash
python 10.prepare_6class_data.py     # 复用旧 4 类清洗图（钢笔→笔、笔记本→本子、橡皮、尺子）
python 11.download_stapler_cup.py    # 爬取订书机、杯子各 120 张
python 12.split_6class.py            # 8:2 划分到 stationery6_split/
python 13.train_6class.py --epochs 15 --models resnet18 alexnet resnet50_finetune
```

数据集图片体积较大，未入仓库，按上面脚本可重新生成。

## 工程脚本（保留旧版完整流水线）

- `1.data_download.py` ~ `7.distillation_predictor.py`：原 7 板块（采集/划分/训练/界面/蒸馏/预测）
- `8.model_compare.py`：旧 5 类五模型对比
- `9.pyqt5_camera_ui.py`：PyQt5 模型可切换界面
- `10/11/12/13`：新版 6 类数据流水线与训练
- `model_loader.py`：通用模型加载器（Web / GUI 共用）

## 依赖

见 `requirements.txt`。核心：Python 3.10+、PyTorch、torchvision、Pillow、numpy。
Web 后端零第三方 Web 框架，仅用标准库 `http.server`。
