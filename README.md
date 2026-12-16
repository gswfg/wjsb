# 文具图像分类系统（stationery_recognition）

基于 PyTorch 的文具图像分类项目：爬虫采集 → 清洗划分 → CNN 训练 → 知识蒸馏 →
桌面界面 / 摄像头识别 / Web 端（用户 + 管理员）。

项目提供**两套模型**，可随时切换对比：

| 模型 | 输入 | 测试集准确率 |
|---|---|---|
| 四层 CNN（教师） | 128×128 | 55.08% |
| 四层 CNN（学生，蒸馏） | 128×128 | 55.72% |
| ResNet18（教师，迁移学习） | 224×224 | **89.63%** |
| ResNet18（学生，蒸馏） | 224×224 | 89.20% |
| AlexNet（教师，迁移学习） | 224×224 | 79.05% |
| AlexNet（学生，蒸馏） | 224×224 | 81.21% |
| ResNet50（从零训练，6 epoch） | 224×224 | 40.60% |
| ResNet50（ImageNet 预训练微调，6 epoch） | 224×224 | 90.50% |
| 八模型加权集成 | — | **93.09%** |

## 分类类别

订书机、笔、本子、尺子、橡皮、杯子（杯子为非文具干扰项）。

## 目录结构

```
wj_recognition/
├── 1.data_download.py            # 百度图片爬虫（多页）
├── 2.split_data.py               # 数据清洗 + 8:2 划分
├── 3.train_cnn.py                # 四层 CNN 教师模型
├── 3.train_resnet18.py           # ResNet18 迁移学习（第二套）
├── 3.train_alexnet.py            # AlexNet 迁移学习
├── 3.train_resnet50_scratch.py   # ResNet50 从零训练
├── 3.train_resnet50_finetune.py  # ResNet50 预训练微调
├── 4.classifier_ui.py            # 桌面版：本地图片（可切模型）
├── 5.classifier_camera_ui.py     # 桌面版：摄像头 + 拍照（可切模型）
├── 6.distillation_cnn.py         # 四层 CNN 知识蒸馏
├── 6.distillation_resnet18.py    # ResNet18 知识蒸馏
├── 6.distillation_alexnet.py     # AlexNet 知识蒸馏
├── 7.distillation_predictor.py   # 八模型 + 集成，九种模式预测
├── 8.pyqt5_classifier.py         # PyQt5 界面（5 个模型可切换）
├── single_data_download.py       # 单类别爬虫
├── user_info.txt                 # 桌面端账号
├── 拓展.txt
├── models/
│   ├── stationery_classification_model.pth   # 四层 CNN 教师
│   ├── distilled_stationery_model.pth        # 四层 CNN 学生
│   ├── resnet18_stationery_model.pth         # ResNet18 教师
│   ├── distilled_resnet18_model.pth          # ResNet18 学生
│   ├── alexnet_stationery_model.pth          # AlexNet 教师（未入仓库，需本地训练）
│   └── distilled_alexnet_model.pth           # AlexNet 学生（未入仓库，需本地训练）
├── images/                       # 演示图片
├── fastapi/                      # FastAPI 独立目录
│   ├── web/                      # FastAPI + Vue 网页版（用户端+管理员端）
│   │   ├── main.py / routers/ / services/ / models.py / schemas.py ...
│   │   └── frontend/             # Vue 3 前端（构建后由后端托管）
│   └── demo/                     # 课堂练习：商品 CRUD（FastAPI + MySQL + Vue）
├── stationery_recognition_web/   # Flask Web 版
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
pip install fastapi "uvicorn[standard]" python-multipart pymysql cryptography sqlalchemy python-dotenv
# Vue 前端还需要 Node.js（npm）
```

## 运行流程

```powershell
python 1.data_download.py        # 采集图片（已有数据可跳过）
python 2.split_data.py           # 清洗并划分训练/测试集

python 3.train_cnn.py            # 训练四层 CNN（约 7 分钟）
python 6.distillation_cnn.py     # 蒸馏四层 CNN 学生（约 17 分钟）
python 3.train_resnet18.py       # 训练 ResNet18（约 6 分钟）
python 6.distillation_resnet18.py  # ResNet18 蒸馏（约 10 分钟）
python 3.train_alexnet.py        # 训练 AlexNet
python 6.distillation_alexnet.py # AlexNet 蒸馏
python 3.train_resnet50_scratch.py   # ResNet50 从零训练
python 3.train_resnet50_finetune.py  # ResNet50 预训练微调

python 4.classifier_ui.py        # 桌面界面（下拉切换 4 个模型）
python 5.classifier_camera_ui.py
python 7.distillation_predictor.py
python 8.pyqt5_classifier.py     # PyQt5 多模型对比界面
```

## Web 版

### FastAPI + Vue（推荐）

结构：`fastapi/web/` 后端模块化（`main.py / config.py / database.py / models.py / schemas.py / security.py / deps.py / seed.py / routers/ / services/`），前端在 `frontend/` 里，是 Vue 3 项目（Vue Router + Axios），`npm run build` 后由 FastAPI 直接托管。

```powershell
# 后端（5001，已构建的 Vue 页面由它托管）
cd fastapi\web
..\..\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 5001
# 浏览器打开 http://127.0.0.1:5001 ；接口文档 http://127.0.0.1:5001/docs

# 前端开发（可选，热更新；5174 端口，/api 代理到 5001）
cd fastapi\web\frontend
npm install
npm run dev
npm run build
```

- MySQL：`127.0.0.1:3306`，root / 123456，库 `fastapi_db`（`config.py` + `.env`）
- 管理员：admin / admin123；普通用户可注册（testuser、fauser 密码 123456，gsw 密码 1234）

### Flask 版（旧版，仍可用）

```powershell
cd stationery_recognition_web\backend
..\..\.venv\Scripts\python.exe app.py
# 浏览器打开 http://127.0.0.1:5000
```

### 账号（两版一致）

| 角色 | 账号 | 密码 |
|---|---|---|
| 管理员 | admin | admin123 |
| 普通用户 | 自行注册 | — |

### 用户端功能

- 注册 / 登录 / 退出
- 上传/拖拽选图、摄像头拍照
- 九种预测模式：四层 CNN / CNN 学生 / ResNet18 / ResNet18 学生 / AlexNet / AlexNet 学生 / ResNet50 微调 / ResNet50 从零 / 八模型集成
- 结果：类别、置信度、概率分布
- 识别历史：缩略图、分页、删除、类别统计
- 个人中心：修改密码、识别统计
- 意见反馈

### 管理员端功能

- 数据看板：用户数、识别总数、今日识别、待处理反馈、类别分布、最近记录
- 用户管理：搜索、启用/禁用、重置密码、删除
- 识别记录：筛选、分页、导出 CSV
- 模型管理：查看八套模型信息、设置默认模式、上传新模型
- 反馈管理、操作日志

## 商品管理练习（fastapi/demo）

老师课堂的 FastAPI + MySQL + Vue 练习：`main.py / database.py / models.py / schemas.py / crud.py`，前端 `fastapi/demo/frontend`（Vue 3 + Axios，弹窗增删改查）。

```powershell
cd fastapi\demo
..\..\.venv\Scripts\python.exe -m uvicorn main:app --reload        # 8000
cd fastapi\demo\frontend
npm run dev                                                            # 5173
```

接口：`GET/POST /items`、`GET/PUT/DELETE /items/{id}`。

## 数据说明

原始图片与划分后的数据体积较大，未纳入 Git 仓库。
运行 `1.data_download.py` 与 `2.split_data.py` 可重新生成。
