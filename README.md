# 文具图像分类系统（stationery_recognition）

基于 PyTorch 的文具图像分类项目：爬虫采集 → 清洗划分 → CNN 训练 → 知识蒸馏 →
桌面界面 / 摄像头识别 / 教师-学生-集成预测 / Web 端（用户 + 管理员）。

## 分类类别

订书机、笔、本子、尺子、橡皮、杯子（杯子为非文具干扰项）。

## 目录结构

```
wj_recognition/
├── 1.data_download.py            # 百度图片爬虫（多页）
├── 2.split_data.py               # 数据清洗 + 8:2 划分
├── 3.train_cnn.py                # 教师模型训练
├── 4.classifier_ui.py            # 桌面版：本地图片
├── 5.classifier_camera_ui.py     # 桌面版：摄像头 + 拍照
├── 6.distillation_cnn.py         # 知识蒸馏
├── 7.distillation_predictor.py   # 教师/学生/集成预测
├── single_data_download.py       # 单类别爬虫
├── user_info.txt                 # 桌面端账号
├── 拓展.txt
├── models/                       # 教师模型 / 学生模型
├── images/                       # 演示图片
├── stationery_recognition_web/   # Web 版
│   ├── backend/                  # Flask 后端（app.py / db.py / predictor.py）
│   └── frontend/                 # 模板 + 静态资源
└── requirements.txt
```

## 环境

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install numpy pillow opencv-python requests matplotlib tqdm flask
```

## 运行流程

```powershell
python 1.data_download.py      # 采集图片（已有数据可跳过）
python 2.split_data.py         # 清洗并划分训练/测试集
python 3.train_cnn.py          # 训练教师模型
python 6.distillation_cnn.py   # 蒸馏学生模型
python 4.classifier_ui.py      # 桌面界面
python 5.classifier_camera_ui.py
python 7.distillation_predictor.py
```

## Web 版

```powershell
cd stationery_recognition_web\backend
..\..\.venv\Scripts\python.exe app.py
# 浏览器打开 http://127.0.0.1:5000
```

默认账号：

| 角色 | 账号 | 密码 |
|---|---|---|
| 管理员 | admin | admin123 |
| 普通用户 | 自行注册 | — |

### 用户端功能

- 注册 / 登录 / 退出
- 拖拽上传图片、本地选择、摄像头拍照
- 三种预测模式：教师模型 / 学生模型 / 集成模型
- 识别结果：类别、置信度、Top-3 概率条
- 识别历史：缩略图、分页、删除、类别统计
- 个人中心：修改密码、识别统计、反馈记录
- 意见反馈

### 管理员端功能

- 数据看板：用户数、识别总数、今日识别、待处理反馈、类别分布、最近记录
- 用户管理：搜索、启用/禁用、重置密码、删除
- 识别记录：按类别筛选、分页、导出 CSV
- 模型管理：查看教师/学生模型信息、设置默认预测模式、上传新模型（自动热加载）
- 反馈管理：查看、标记已处理
- 操作日志：登录、预测、管理操作留痕

## 数据说明

原始图片与划分后的数据体积较大，未纳入 Git 仓库。
运行 `1.data_download.py` 与 `2.split_data.py` 可重新生成。

## 模型指标（测试集 463 张）

| 模型 | 准确率 |
|---|---|
| 教师模型（四层 CNN） | 54.64% |
| 学生模型（蒸馏） | 57.67% |
| 集成模型 | 55.08% |
