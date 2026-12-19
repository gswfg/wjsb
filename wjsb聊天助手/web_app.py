# -*- coding: utf-8 -*-
"""
Web 文具识别聊天助手 —— 后端（带用户登录 / 管理员后台）

功能：
1. 聊天助手：上传图片识别 6 类文具，或输入文字提问，返回 JSON 结构化结果。
2. 识别类别（仅 6 类）：订书机、笔、本子、尺子、橡皮、杯子。
   其中「杯子」为非文具干扰项。
3. 登录系统：账号来自 user_info.txt（格式 用户名:密码），admin 为管理员。
4. 管理员端：用户管理、全部识别记录、类别统计、纠错反馈。
5. 后端只用 Python 标准库 http.server；前端为 chat_frontend.html。

运行：python web_app.py  →  浏览器打开 http://127.0.0.1:8000
账号：admin / 123456（管理员），user / 123456（普通用户）
按 Ctrl+C 停止服务。
"""

import os
import io
import sys
import json
import time
import base64
import secrets
import threading
import urllib.parse
from datetime import datetime
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

from model_loader import load_checkpoint, build_preprocess

# =============================================================================
# 一、全局配置
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 优先用 6 类模型；不存在则回退旧 5 类模型（保证服务仍可启动）
MODEL_PATH = os.path.join(BASE_DIR, "models", "v6", "resnet18_best.pth")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(BASE_DIR, "models", "stationery_classification_model.pth")
FRONTEND_FILE = os.path.join(BASE_DIR, "chat_frontend.html")
USER_FILE = os.path.join(BASE_DIR, "user_info.txt")
HISTORY_FILE = os.path.join(BASE_DIR, "recognition_history.json")
FEEDBACK_FILE = os.path.join(BASE_DIR, "feedback.json")
IMG_SIZE = 128
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
HOST = "127.0.0.1"
PORT = 8000
# 支持命令行指定端口：python web_app.py 8010（默认 8000）
if len(sys.argv) > 1 and sys.argv[1].isdigit():
    PORT = int(sys.argv[1])
ADMIN_USERS = {"admin"}          # 这些用户名视为管理员

# 线程锁：保护账号文件与会话/历史/反馈字典
lock = threading.Lock()
sessions = {}                     # {token: {"username":..., "role":...}}
history = []                      # 识别记录 [{"user","class","confidence","time","correct"}]
feedback = []                     # 纠错反馈 [{"user","pred","correct","time","status"}]

# =============================================================================
# 规定类别体系（仅 6 类，聊天助手核心规则）
# =============================================================================
STATIONERY_CLASSES = ["订书机", "笔", "本子", "尺子", "橡皮", "杯子"]
NON_STATIONERY = {"杯子"}          # 非文具干扰项
IS_STATIONERY = {c: (c not in NON_STATIONERY) for c in STATIONERY_CLASSES}
UNREADABLE_MSG = "无法识别，请上传清晰、主体明确的图片。"
QA_IRRELEVANT_MSG = "仅回答与本项目及六类物品相关的问题。"


def load_json(path, default):
    """从 JSON 文件加载列表，文件不存在或损坏时返回默认值。"""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else default
    except Exception:
        return default


def save_json(path, data):
    """把列表写入 JSON 文件（持久化，重启不丢）。"""
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"  [警告] 保存 {path} 失败：{e}", flush=True)


# 启动时从文件恢复历史与反馈
history = load_json(HISTORY_FILE, [])
feedback = load_json(FEEDBACK_FILE, [])

# =============================================================================
# 二、模型定义（与 3.train_cnn.py 完全一致）
# =============================================================================
class StationeryCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(128 * 8 * 8, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def load_model():
    """用通用加载器按 checkpoint 架构还原模型（默认 ResNet18，老师指定）。"""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"找不到模型：{MODEL_PATH}\n请先运行 8.model_compare.py 或 3.train_cnn.py。")
    model, names, img_size, meta = load_checkpoint(MODEL_PATH, device=torch.device("cpu"))
    preprocess = build_preprocess(img_size)
    return model, names, preprocess, meta


print("正在加载模型...", flush=True)
MODEL, CLASS_NAMES, PREPROCESS, META = load_model()
print(f"模型就绪：{len(CLASS_NAMES)} 类 {CLASS_NAMES}，准确率 {META['accuracy']*100:.2f}%", flush=True)


def predict_pil(image):
    x = PREPROCESS(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(MODEL(x), dim=1)[0]
    vals = probs.tolist()
    top = max(range(len(vals)), key=lambda i: vals[i])
    return CLASS_NAMES[top], vals[top] * 100, [
        {"name": CLASS_NAMES[i], "prob": vals[i] * 100} for i in range(len(vals))
    ]


# -----------------------------------------------------------------------------
# 聊天助手核心逻辑：类别映射 + 图片识别 + 文字问答
# -----------------------------------------------------------------------------
# 旧 5 类 checkpoint 到新 6 类体系的兼容映射（训练好 6 类模型后即为恒等映射）
LEGACY_MAP = {
    "钢笔": "笔", "笔记本": "本子", "橡皮": "橡皮", "尺子": "尺子",
    "剪刀": "订书机", "杯子": "杯子", "订书机": "订书机", "笔": "笔", "本子": "本子",
}
RECOGNIZE_MIN_CONF = 35.0          # 低于此置信度视为无法辨认


def to_chat_class(name):
    """把模型的类别名映射到规定的 6 类之一。"""
    return LEGACY_MAP.get(name, name if name in STATIONERY_CLASSES else "笔")


def recognize_image(image):
    """按系统提示词的识别规则返回 JSON：type=recognition。"""
    name, conf, allp = predict_pil(image)
    chat_name = to_chat_class(name)
    # 规则 4：主体不清 / 置信度过低 → 固定输出
    if conf < RECOGNIZE_MIN_CONF:
        return {"type": "recognition", "status": "unreadable", "items": [],
                "message": UNREADABLE_MSG, "confidence": round(conf, 2)}
    note = "干扰项，不属于文具" if chat_name in NON_STATIONERY else "属于文具"
    return {
        "type": "recognition",
        "status": "ok",
        "items": [{"name": chat_name, "is_stationery": IS_STATIONERY[chat_name],
                   "note": note}],
        "note": "",
        "confidence": round(conf, 2),
        "classes": [{"name": to_chat_class(p["name"]), "prob": round(p["prob"], 2)}
                    for p in allp],
        "raw_class": name,
    }


def answer_text(text):
    """纯文字问答：只回答与本项目及 6 类物品相关的问题，否则 related=false。"""
    q = (text or "").strip()
    if not q:
        return {"type": "qa", "related": False, "answer": "", "message": QA_IRRELEVANT_MSG}

    # 命中任一规定类别 → 给该类别的判定
    for c in STATIONERY_CLASSES:
        if c in q:
            yes = IS_STATIONERY[c]
            ans = f"{c}：{'文具' if yes else '非文具（干扰项，不属于文具）'}。"
            if "是" in q and "吗" in q:
                ans = f"{'是' if yes else '不是'}。{c}属于{'文具' if yes else '非文具（干扰项）'}。"
            return {"type": "qa", "related": True, "answer": ans}

    # 项目相关的问题
    project_kw = ["文具", "项目", "识别", "类别", "分类", "助手", "模型", "上传", "图片", "怎么用", "功能"]
    if any(k in q for k in project_kw):
        return {"type": "qa", "related": True,
                "answer": ("本项目为 Web 文具识别聊天助手，仅识别 6 类：订书机、笔、本子、"
                           "尺子、橡皮、杯子（杯子为非文具干扰项）。上传图片即可识别，"
                           "或输入与这些类别相关的问题。")}

    # 与项目无关 → 不作答
    return {"type": "qa", "related": False, "answer": "", "message": QA_IRRELEVANT_MSG}

# =============================================================================
# 三、账号与会话
# =============================================================================
def load_users():
    """读取 user_info.txt -> [{username, password, role}]"""
    users = []
    if not os.path.exists(USER_FILE):
        return [{"username": "admin", "password": "123456", "role": "admin"},
                {"username": "user", "password": "123456", "role": "user"}]
    with open(USER_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            u, p = line.split(":", 1)
            u, p = u.strip(), p.strip()
            if not u:
                continue
            role = "admin" if u.lower() in ADMIN_USERS else "user"
            users.append({"username": u, "password": p, "role": role})
    return users


def save_users(users):
    with open(USER_FILE, "w", encoding="utf-8") as f:
        for u in users:
            f.write(f"{u['username']}:{u['password']}\n")


def verify_login(username, password):
    for u in load_users():
        if u["username"].lower() == username.strip().lower() and u["password"] == password.strip():
            return u
    return None


def get_session(handler):
    """从 Cookie 解析当前会话，返回 user dict 或 None。"""
    cookie = handler.headers.get("Cookie", "")
    token = None
    for part in cookie.split(";"):
        if part.strip().startswith("sessionid="):
            token = part.strip().split("=", 1)[1]
            break
    with lock:
        return sessions.get(token)

# =============================================================================
# 四、HTTP 处理
# =============================================================================
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # 静默访问日志

    def _send(self, status, body, content_type, extra_headers=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status=200, extra_headers=None):
        self._send(status, json.dumps(obj, ensure_ascii=False),
                   "application/json; charset=utf-8", extra_headers)

    def _body(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}

    # ---------- GET ----------
    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        user = get_session(self)

        if path in ("/", "/index.html"):
            with open(FRONTEND_FILE, encoding="utf-8") as f:
                html = f.read()
            self._send(200, html, "text/html; charset=utf-8")
        elif path == "/api/me":
            if user:
                self._json({"logged_in": True, "username": user["username"],
                            "role": user["role"]})
            else:
                self._json({"logged_in": False})
        elif path == "/api/info":
            self._json({"classes": STATIONERY_CLASSES,
                        "model_classes": CLASS_NAMES,
                        "model": META.get("model_name", "unknown"),
                        "accuracy": round(META["accuracy"] * 100, 2),
                        "epochs": META["epochs"]})
        elif path == "/api/history":
            if not user:
                self._json({"success": False, "error": "请先登录"}, 401); return
            with lock:
                rows = [h for h in history if user["role"] == "admin" or h["user"] == user["username"]]
            self._json({"success": True, "history": rows[-50:]})
        elif path == "/api/admin/users":
            if not user or user["role"] != "admin":
                self._json({"success": False, "error": "需要管理员权限"}, 403); return
            with lock:
                users = load_users()
            self._json({"success": True,
                        "users": [{"username": u["username"], "role": u["role"]} for u in users]})
        elif path == "/api/admin/stats":
            if not user or user["role"] != "admin":
                self._json({"success": False, "error": "需要管理员权限"}, 403); return
            with lock:
                total = len(history)
                counts = {c: 0 for c in STATIONERY_CLASSES}
                users = load_users()
                for h in history:
                    if h["class"] in counts:
                        counts[h["class"]] += 1
            data_root = os.path.join(BASE_DIR, "stationery6_split")
            if not os.path.isdir(data_root):
                data_root = os.path.join(BASE_DIR, "stationery_images_split")
            dataset = {}
            for split in ("train", "test"):
                d = os.path.join(data_root, split)
                if os.path.isdir(d):
                    dataset[split] = {c: len([f for f in os.listdir(os.path.join(d, c))
                                         if f.lower().endswith((".jpg", ".png", ".jpeg", ".bmp"))])
                                      for c in STATIONERY_CLASSES if os.path.isdir(os.path.join(d, c))}
            corrected = sum(1 for h in history if h.get("correct"))
            pending_fb = sum(1 for f in feedback if f.get("status") == "pending")
            self._json({"success": True, "total": total, "class_counts": counts,
                        "user_count": len(users), "dataset": dataset,
                        "corrected": corrected, "pending_feedback": pending_fb,
                        "model": META.get("model_name", "unknown"),
                        "accuracy": round(META["accuracy"] * 100, 2), "epochs": META["epochs"]})
        elif path == "/api/admin/feedback":
            if not user or user["role"] != "admin":
                self._json({"success": False, "error": "需要管理员权限"}, 403); return
            with lock:
                rows = list(feedback)
            self._json({"success": True, "feedback": rows[-100:]})
        elif path == "/api/export":
            # 导出识别记录 CSV（管理员全部，普通用户仅自己）
            if not user:
                self._json({"success": False, "error": "请先登录"}, 401); return
            with lock:
                rows = [h for h in history if user["role"] == "admin" or h["user"] == user["username"]]
            lines = ["时间,用户,识别结果,置信度(%),用户纠正"]
            for h in rows:
                def esc(v):
                    return '"' + str(v).replace('"', '""') + '"'
                lines.append(",".join([esc(h.get("time", "")), esc(h.get("user", "")),
                                       esc(h.get("class", "")), esc(h.get("confidence", "")),
                                       esc(h.get("correct", ""))]))
            csv_text = "\ufeff" + "\n".join(lines)  # BOM 让 Excel 正确识别中文
            self._send(200, csv_text, "text/csv; charset=utf-8",
                       {"Content-Disposition": 'attachment; filename="recognition_history.csv"'})
        else:
            self._send(404, "Not Found", "text/plain; charset=utf-8")

    # ---------- POST ----------
    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        user = get_session(self)

        if path == "/api/register":
            data = self._body()
            u, p = data.get("username", "").strip(), data.get("password", "").strip()
            if not u or not p:
                self._json({"success": False, "error": "用户名和密码不能为空"}); return
            if len(u) > 20 or len(p) > 40:
                self._json({"success": False, "error": "用户名或密码过长"}); return
            if u.lower() in ADMIN_USERS:
                self._json({"success": False, "error": "该用户名为管理员专用，不可注册"}); return
            with lock:
                users = load_users()
                if any(x["username"].lower() == u.lower() for x in users):
                    self._json({"success": False, "error": "用户名已存在"}); return
                users.append({"username": u, "password": p, "role": "user"})
                save_users(users)
            # 注册成功自动登录
            token = secrets.token_hex(16)
            with lock:
                sessions[token] = {"username": u, "role": "user"}
            self._json({"success": True, "username": u, "role": "user"},
                       extra_headers={"Set-Cookie": f"sessionid={token}; Path=/; HttpOnly"})
        elif path == "/api/login":
            data = self._body()
            acct = verify_login(data.get("username", ""), data.get("password", ""))
            if not acct:
                self._json({"success": False, "error": "用户名或密码错误"}); return
            token = secrets.token_hex(16)
            with lock:
                sessions[token] = {"username": acct["username"], "role": acct["role"]}
            self._json({"success": True, "username": acct["username"], "role": acct["role"]},
                       extra_headers={"Set-Cookie": f"sessionid={token}; Path=/; HttpOnly"})
        elif path == "/api/logout":
            cookie = self.headers.get("Cookie", "")
            for part in cookie.split(";"):
                if part.strip().startswith("sessionid="):
                    with lock:
                        sessions.pop(part.strip().split("=", 1)[1], None)
            self._json({"success": True},
                       extra_headers={"Set-Cookie": "sessionid=; Path=/; Max-Age=0"})
        elif path == "/api/chat":
            """聊天助手统一入口：有图片则识别，无图片则文字问答。"""
            if not user:
                self._json({"success": False, "error": "请先登录"}, 401); return
            try:
                data = self._body()
                text = data.get("text", "").strip()
                img_b64 = data.get("image", "")
                if img_b64:
                    if "," in img_b64:
                        img_b64 = img_b64.split(",", 1)[1]
                    image = Image.open(io.BytesIO(base64.b64decode(img_b64)))
                    result = recognize_image(image)
                    # 记录历史（仅成功识别时）
                    if result["status"] == "ok":
                        item = result["items"][0]
                        with lock:
                            history.append({"user": user["username"],
                                            "class": item["name"],
                                            "confidence": result["confidence"],
                                            "correct": "",
                                            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
                            save_json(HISTORY_FILE, history)
                else:
                    result = answer_text(text)
                result["success"] = True
                self._json(result)
            except Exception as e:
                self._json({"success": False, "error": str(e)})
        elif path == "/api/predict":
            if not user:
                self._json({"success": False, "error": "请先登录"}, 401); return
            try:
                img_b64 = self._body().get("image", "")
                if "," in img_b64:
                    img_b64 = img_b64.split(",", 1)[1]
                image = Image.open(io.BytesIO(base64.b64decode(img_b64)))
                name, conf, allp = predict_pil(image)
                with lock:
                    history.append({"user": user["username"], "class": name,
                                    "confidence": round(conf, 2), "correct": "",
                                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
                    save_json(HISTORY_FILE, history)
                self._json({"success": True, "class": name, "confidence": round(conf, 2),
                            "all": [{"name": p["name"], "prob": round(p["prob"], 2)} for p in allp]})
            except Exception as e:
                self._json({"success": False, "error": str(e)})
        elif path == "/api/feedback":
            # 用户提交识别纠错：pred=识别结果，correct=用户认为的正确类别
            if not user:
                self._json({"success": False, "error": "请先登录"}, 401); return
            data = self._body()
            pred, correct = data.get("pred", "").strip(), data.get("correct", "").strip()
            if not pred or not correct:
                self._json({"success": False, "error": "信息不完整"}); return
            if pred == correct:
                self._json({"success": False, "error": "正确类别与识别结果相同，无需反馈"}); return
            with lock:
                feedback.append({"user": user["username"], "pred": pred, "correct": correct,
                                 "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                 "status": "pending"})
                save_json(FEEDBACK_FILE, feedback)
                # 回填最近一条该用户该预测的记录为纠错状态
                for h in reversed(history):
                    if h.get("user") == user["username"] and h.get("class") == pred and h.get("correct") == "":
                        h["correct"] = correct
                        break
                save_json(HISTORY_FILE, history)
            self._json({"success": True})
        elif path == "/api/change-password":
            if not user:
                self._json({"success": False, "error": "请先登录"}, 401); return
            data = self._body()
            old, new = data.get("old", "").strip(), data.get("new", "").strip()
            if not old or not new:
                self._json({"success": False, "error": "请填写完整"}); return
            if len(new) > 40:
                self._json({"success": False, "error": "新密码过长"}); return
            with lock:
                users = load_users()
                acct = next((u for u in users if u["username"] == user["username"]), None)
                if not acct or acct["password"] != old:
                    self._json({"success": False, "error": "原密码错误"}); return
                acct["password"] = new
                save_users(users)
            self._json({"success": True})
        elif path == "/api/admin/feedback/handle":
            if not user or user["role"] != "admin":
                self._json({"success": False, "error": "需要管理员权限"}, 403); return
            data = self._body()
            idx = data.get("index")
            with lock:
                if isinstance(idx, int) and 0 <= idx < len(feedback):
                    feedback[idx]["status"] = "resolved"
                    save_json(FEEDBACK_FILE, feedback)
            self._json({"success": True})
        elif path == "/api/admin/user/add":
            if not user or user["role"] != "admin":
                self._json({"success": False, "error": "需要管理员权限"}, 403); return
            data = self._body()
            u, p = data.get("username", "").strip(), data.get("password", "").strip()
            if not u or not p:
                self._json({"success": False, "error": "用户名密码不能为空"}); return
            with lock:
                users = load_users()
                if any(x["username"].lower() == u.lower() for x in users):
                    self._json({"success": False, "error": "用户名已存在"}); return
                users.append({"username": u, "password": p,
                              "role": "admin" if u.lower() in ADMIN_USERS else "user"})
                save_users(users)
            self._json({"success": True})
        elif path == "/api/admin/user/delete":
            if not user or user["role"] != "admin":
                self._json({"success": False, "error": "需要管理员权限"}, 403); return
            u = self._body().get("username", "").strip()
            if u.lower() in ADMIN_USERS:
                self._json({"success": False, "error": "不能删除管理员账号"}); return
            with lock:
                users = [x for x in load_users() if x["username"] != u]
                save_users(users)
            self._json({"success": True})
        else:
            self._send(404, "Not Found", "text/plain; charset=utf-8")

# =============================================================================
# 五、前端单页（登录 + 用户端 + 管理员端）
# =============================================================================
INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>文具识别系统</title>
<style>
:root{--bg:#f5f7fb;--card:#fff;--ink:#1f2733;--sub:#6b7688;--line:#e6eaf0;
 --brand:#4f6ef7;--brand2:#7c5cff;--ok:#1aa260;--warn:#e8590c;--shadow:0 8px 30px rgba(30,50,90,.08)}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif;
 background:linear-gradient(135deg,#eef2ff 0%,#f5f7fb 45%,#fef1f6 100%);
 color:var(--ink);min-height:100vh}
/* ---------- 登录页 ---------- */
#loginView{min-height:100vh;display:flex;align-items:center;justify-content:center;padding:20px}
.login-box{width:100%;max-width:400px;background:var(--card);border-radius:20px;
 box-shadow:var(--shadow);padding:38px 34px;border:1px solid var(--line)}
.login-box .logo{text-align:center;font-size:42px;margin-bottom:8px}
.login-box h1{text-align:center;font-size:24px;margin-bottom:6px}
.login-box .sub{text-align:center;color:var(--sub);font-size:13px;margin-bottom:28px}
.field{margin-bottom:16px}
.field label{display:block;font-size:13px;color:var(--sub);margin-bottom:6px}
.field input{width:100%;padding:12px 14px;border:1px solid var(--line);border-radius:10px;
 font-size:14px;outline:none;transition:.2s}
.field input:focus{border-color:var(--brand);box-shadow:0 0 0 3px rgba(79,110,247,.1)}
.btn{width:100%;padding:12px;border:none;border-radius:10px;color:#fff;font-size:15px;
 font-weight:600;cursor:pointer;transition:.2s;
 background:linear-gradient(90deg,var(--brand),var(--brand2))}
.btn:hover{opacity:.9;transform:translateY(-1px)}.btn:disabled{opacity:.5;cursor:not-allowed}
.hintbox{margin-top:20px;padding:12px;background:#f7f9ff;border-radius:10px;font-size:12px;
 color:var(--sub);line-height:1.9}
.hintbox b{color:var(--brand)}
.switchline{text-align:center;font-size:13px;color:var(--sub);margin-top:16px}
.switchline .link{color:var(--brand);cursor:pointer;font-weight:600}
.switchline .link:hover{text-decoration:underline}
.err{color:#e03131;font-size:13px;min-height:18px;margin-top:6px}
/* ---------- 主应用 ---------- */
#appView{display:none}
.topbar{background:var(--card);border-bottom:1px solid var(--line);padding:14px 28px;
 display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;z-index:10}
.topbar .brand{font-size:19px;font-weight:700;
 background:linear-gradient(90deg,var(--brand),var(--brand2));
 -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.topbar .right{display:flex;align-items:center;gap:14px;font-size:13px}
.role-tag{padding:3px 10px;border-radius:12px;font-size:12px;background:#eef2ff;color:var(--brand)}
.role-tag.admin{background:#fff0e6;color:var(--warn)}
.link{color:var(--sub);cursor:pointer}.link:hover{color:var(--brand)}
.main{max-width:1060px;margin:0 auto;padding:26px 18px}
.nav{display:flex;gap:8px;margin-bottom:22px;flex-wrap:wrap}
.nav button{padding:9px 18px;border:1px solid var(--line);background:var(--card);
 border-radius:10px;cursor:pointer;font-size:14px;color:var(--sub);transition:.2s}
.nav button.active{background:var(--brand);color:#fff;border-color:var(--brand)}
.page{display:none}.page.active{display:block}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:22px}
@media(max-width:760px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border-radius:16px;box-shadow:var(--shadow);padding:22px;border:1px solid var(--line)}
.card h2{font-size:16px;margin-bottom:16px;display:flex;align-items:center;gap:8px}
.card h2 .dot{width:8px;height:8px;border-radius:50%;background:var(--brand)}
.tabs{display:flex;gap:8px;margin-bottom:16px}
.tab{flex:1;padding:9px;border:1px solid var(--line);border-radius:10px;background:#fafbfe;
 cursor:pointer;font-size:14px;color:var(--sub);transition:.2s}
.tab.active{background:var(--brand);color:#fff;border-color:var(--brand)}
.drop{border:2px dashed #cbd5e1;border-radius:14px;min-height:220px;display:flex;
 flex-direction:column;align-items:center;justify-content:center;cursor:pointer;transition:.2s;
 background:#fafbfe;overflow:hidden}
.drop:hover{border-color:var(--brand);background:#f4f6ff}
.drop img{max-width:100%;max-height:250px;border-radius:10px;display:none}
.drop .hint{color:var(--sub);font-size:14px;text-align:center;line-height:1.9}
.drop .hint .big{font-size:34px;display:block;margin-bottom:6px}
#video{width:100%;border-radius:10px;display:none;background:#000}
.btn.ghost{background:#f1f4ff;color:var(--brand);margin-top:8px}
.btn.small{width:auto;padding:8px 16px;font-size:13px}
.top-name{font-size:34px;font-weight:700;margin:6px 0}
.top-conf{font-size:15px;color:var(--sub);margin-bottom:20px}.top-conf b{color:var(--ok);font-size:20px}
.bar-row{margin:11px 0}.bar-label{display:flex;justify-content:space-between;font-size:13px;margin-bottom:5px}
.bar-track{height:9px;background:#eef1f6;border-radius:6px;overflow:hidden}
.bar-fill{height:100%;border-radius:6px;transition:width .6s ease;background:linear-gradient(90deg,#4f6ef7,#7c5cff)}
.bar-row.win .bar-fill{background:linear-gradient(90deg,#1aa260,#38d39f)}
.bar-row.win .bar-label{color:var(--ok);font-weight:700}
.lowwarn{margin:0 0 14px;padding:8px 12px;border-radius:9px;background:#fff7ed;color:var(--warn);font-size:12px}
.fixbar{margin-top:18px;padding-top:14px;border-top:1px solid var(--line);
 display:flex;align-items:center;gap:8px;font-size:12px;color:var(--sub);flex-wrap:wrap}
.fixbar select{flex:1;min-width:90px;padding:8px 10px;border:1px solid var(--line);
 border-radius:9px;font-size:13px;outline:none}
.placeholder{color:#b6becc;font-size:14px;min-height:220px;display:flex;flex-direction:column;
 align-items:center;justify-content:center;gap:12px}.placeholder .ic{font-size:52px;opacity:.5}
.spin{width:34px;height:34px;border:3px solid #e6eaf0;border-top-color:var(--brand);
 border-radius:50%;animation:sp .8s linear infinite;margin:60px auto}
@keyframes sp{to{transform:rotate(360deg)}}
/* 表格 / 统计 */
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:10px 8px;border-bottom:1px solid var(--line)}
th{color:var(--sub);font-weight:600}tr:last-child td{border-bottom:none}
.stat-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px;margin-bottom:22px}
.stat{background:linear-gradient(135deg,#f7f9ff,#fff);border:1px solid var(--line);
 border-radius:14px;padding:18px}.stat .num{font-size:28px;font-weight:700;color:var(--brand)}
.stat .lbl{font-size:12px;color:var(--sub);margin-top:4px}
.chip{display:inline-block;padding:2px 9px;border-radius:10px;font-size:12px}
.chip.admin{background:#fff0e6;color:var(--warn)}.chip.user{background:#eef2ff;color:var(--brand)}
.addrow{display:flex;gap:8px;margin-top:14px}
.addrow input{flex:1;padding:9px 11px;border:1px solid var(--line);border-radius:9px;font-size:13px;outline:none}
.notice{font-size:12px;color:var(--sub);margin-top:10px}
.toast{position:fixed;top:20px;left:50%;transform:translateX(-50%);background:#1f2733;color:#fff;
 padding:10px 20px;border-radius:10px;font-size:13px;z-index:99;display:none}
</style>
</head>
<body>
<div class="toast" id="toast"></div>

<!-- 登录 / 注册 -->
<div id="loginView">
  <div class="login-box">
    <div class="logo">✏️</div>
    <h1 id="authTitle">文具识别系统</h1>
    <div class="sub" id="authSub">登录后使用 AI 识别文具</div>

    <!-- 登录表单 -->
    <div id="loginForm">
      <div class="field"><label>用户名</label><input id="loginUser" placeholder="请输入用户名" autocomplete="username"></div>
      <div class="field"><label>密码</label><input id="loginPass" type="password" placeholder="请输入密码" autocomplete="current-password"></div>
      <div class="err" id="loginErr"></div>
      <button class="btn" onclick="doLogin()">登 录</button>
      <div class="switchline">还没有账号？<span class="link" onclick="showAuth('register')">立即注册</span></div>
      <div class="hintbox">
        <b>测试账号</b><br>
        管理员：admin / 123456（含管理后台）<br>
        普通用户：user / 123456（仅识别功能）
      </div>
    </div>

    <!-- 注册表单 -->
    <div id="registerForm" style="display:none">
      <div class="field"><label>用户名</label><input id="regUser" placeholder="请输入用户名（≤20字符）" autocomplete="username"></div>
      <div class="field"><label>密码</label><input id="regPass" type="password" placeholder="请输入密码（≤40字符）" autocomplete="new-password"></div>
      <div class="field"><label>确认密码</label><input id="regPass2" type="password" placeholder="再输入一次密码" autocomplete="new-password"></div>
      <div class="err" id="regErr"></div>
      <button class="btn" onclick="doRegister()">注 册 并 登 录</button>
      <div class="switchline">已有账号？<span class="link" onclick="showAuth('login')">返回登录</span></div>
      <div class="hintbox">注册后为<b>普通用户</b>，可使用识别功能。<br>管理员账号由系统内置，不可自行注册。</div>
    </div>
  </div>
</div>

<!-- 主应用 -->
<div id="appView">
  <div class="topbar">
    <div class="brand">✏️ 文具识别系统</div>
    <div class="right">
      <span id="who"></span><span class="role-tag" id="roleTag"></span>
      <span class="link" onclick="doLogout()">退出登录</span>
    </div>
  </div>
  <div class="main">
    <div class="nav" id="nav"></div>

    <!-- 识别页 -->
    <div class="page active" id="page-predict">
      <div class="grid">
        <div class="card">
          <h2><span class="dot"></span>输入图片</h2>
          <div class="tabs">
            <div class="tab active" id="tabUpload" onclick="switchTab('upload')">📁 上传图片</div>
            <div class="tab" id="tabCamera" onclick="switchTab('camera')">📷 摄像头</div>
          </div>
          <div id="uploadPanel">
            <div class="drop" id="drop" onclick="document.getElementById('file').click()">
              <div class="hint" id="hint"><span class="big">🖼️</span>点击选择图片，或拖到此处<br>支持 jpg / png / bmp</div>
              <img id="preview" alt="预览">
            </div>
            <input type="file" id="file" accept="image/*" style="display:none">
          </div>
          <div id="cameraPanel" style="display:none">
            <video id="video" autoplay playsinline></video>
            <canvas id="canvas" style="display:none"></canvas>
            <button class="btn" id="snapBtn" onclick="snap()">📸 拍照并识别</button>
            <button class="btn ghost" id="camStartBtn" onclick="startCamera()">开启摄像头</button>
          </div>
          <button class="btn" id="predictBtn" onclick="doPredict()" disabled>🔍 开始识别</button>
        </div>
        <div class="card">
          <h2><span class="dot" style="background:var(--ok)"></span>识别结果</h2>
          <div id="result"><div class="placeholder"><div class="ic">✨</div><div>识别结果会显示在这里</div></div></div>
        </div>
      </div>
    </div>

    <!-- 我的记录 -->
    <div class="page" id="page-history">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;flex-wrap:wrap;gap:10px">
          <h2 style="margin:0"><span class="dot"></span><span id="historyTitle">识别记录</span></h2>
          <a href="/api/export" class="btn small" style="text-decoration:none;text-align:center">⬇️ 导出 CSV</a>
        </div>
        <div id="historyBox"><div class="spin"></div></div>
      </div>
    </div>

    <!-- 管理后台 -->
    <div class="page" id="page-admin">
      <div class="stat-grid" id="statGrid"></div>
      <div class="grid">
        <div class="card">
          <h2><span class="dot"></span>用户管理</h2>
          <div id="userBox"><div class="spin"></div></div>
          <div class="addrow">
            <input id="newUser" placeholder="新用户名">
            <input id="newPass" placeholder="密码">
            <button class="btn small" onclick="addUser()">添加</button>
          </div>
          <div class="notice">账号保存在 user_info.txt；admin 为内置管理员，不可删除。</div>
        </div>
        <div class="card">
          <h2><span class="dot" style="background:var(--ok)"></span>类别识别统计</h2>
          <div id="classStatBox"><div class="spin"></div></div>
          <h2 style="margin-top:22px"><span class="dot"></span>数据集图片数量</h2>
          <div id="datasetBox"></div>
        </div>
      </div>
      <div class="card" style="margin-top:22px">
        <h2><span class="dot" style="background:var(--warn)"></span>纠错反馈 <span id="fbCount" class="chip user" style="margin-left:6px">0 待处理</span></h2>
        <div id="feedbackBox"><div class="spin"></div></div>
      </div>
    </div>

    <!-- 个人中心 -->
    <div class="page" id="page-profile">
      <div class="grid">
        <div class="card">
          <h2><span class="dot"></span>账号信息</h2>
          <div id="profileBox"></div>
        </div>
        <div class="card">
          <h2><span class="dot" style="background:var(--ok)"></span>修改密码</h2>
          <div class="field"><label>原密码</label><input id="oldPass" type="password" placeholder="请输入原密码"></div>
          <div class="field"><label>新密码</label><input id="newPass1" type="password" placeholder="请输入新密码"></div>
          <div class="field"><label>确认新密码</label><input id="newPass2" type="password" placeholder="再输入一次新密码"></div>
          <div class="err" id="pwErr"></div>
          <button class="btn" onclick="changePassword()">确认修改</button>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
let ME=null, currentDataURL=null, stream=null;

function toast(msg){const t=document.getElementById('toast');t.textContent=msg;t.style.display='block';
 clearTimeout(t._t);t._t=setTimeout(()=>t.style.display='none',2000);}

// ---------- 初始化 ----------
fetch('/api/me').then(r=>r.json()).then(me=>{
  ME=me;
  if(me.logged_in) enterApp();
  else showLogin();
});

function showLogin(){document.getElementById('loginView').style.display='flex';
 document.getElementById('appView').style.display='none';showAuth('login');}
function showAuth(mode){
  const reg = mode==='register';
  document.getElementById('loginForm').style.display = reg?'none':'block';
  document.getElementById('registerForm').style.display = reg?'block':'none';
  document.getElementById('authTitle').textContent = reg?'注册账号':'文具识别系统';
  document.getElementById('authSub').textContent = reg?'创建普通用户账号':'登录后使用 AI 识别文具';
  document.getElementById('loginErr').textContent='';
  document.getElementById('regErr').textContent='';
}
function doLogin(){
  const u=document.getElementById('loginUser').value, p=document.getElementById('loginPass').value;
  fetch('/api/login',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({username:u,password:p})}).then(r=>r.json()).then(d=>{
    if(!d.success){document.getElementById('loginErr').textContent=d.error||'登录失败';return;}
    ME={logged_in:true,username:d.username,role:d.role};enterApp();
  });
}
function doRegister(){
  const u=document.getElementById('regUser').value.trim();
  const p=document.getElementById('regPass').value;
  const p2=document.getElementById('regPass2').value;
  const err=document.getElementById('regErr');
  if(!u||!p){err.textContent='用户名和密码不能为空';return;}
  if(p!==p2){err.textContent='两次输入的密码不一致';return;}
  err.textContent='';
  fetch('/api/register',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({username:u,password:p})}).then(r=>r.json()).then(d=>{
    if(!d.success){err.textContent=d.error||'注册失败';return;}
    toast('注册成功，已自动登录');
    ME={logged_in:true,username:d.username,role:d.role};enterApp();
  });
}
function doLogout(){
  fetch('/api/logout',{method:'POST'}).then(()=>{ME={logged_in:false};showLogin();});
}
document.addEventListener('keydown',e=>{
  if(e.key!=='Enter'||document.getElementById('loginView').style.display==='none')return;
  if(document.getElementById('registerForm').style.display!=='none') doRegister();
  else doLogin();
});

function enterApp(){
  showLogin===undefined;
  document.getElementById('loginView').style.display='none';
  document.getElementById('appView').style.display='block';
  document.getElementById('who').textContent='👤 '+ME.username;
  const tag=document.getElementById('roleTag');
  tag.textContent = ME.role==='admin'?'管理员':'普通用户';
  tag.className='role-tag'+(ME.role==='admin'?' admin':'');
  buildNav();
  loadHistory();
  if(ME.role==='admin') loadAdmin();
}

function buildNav(){
  let pages=[['predict','🔍 图片识别'],['history','📋 '+(ME.role==='admin'?'全部记录':'我的记录')]];
  if(ME.role==='admin') pages.push(['admin','⚙️ 管理后台']);
  pages.push(['profile','👤 个人中心']);
  document.getElementById('nav').innerHTML = pages.map((p,i)=>
    `<button class="${i===0?'active':''}" data-p="${p[0]}" onclick="go('${p[0]}')">${p[1]}</button>`).join('');
  document.getElementById('historyTitle').textContent = ME.role==='admin'?'全部识别记录':'我的识别记录';
}
function go(p){
  document.querySelectorAll('.nav button').forEach(b=>b.classList.toggle('active',b.dataset.p===p));
  document.querySelectorAll('.page').forEach(pg=>pg.classList.toggle('active',pg.id==='page-'+p));
  if(p==='history') loadHistory();
  if(p==='admin') loadAdmin();
  if(p==='profile') loadProfile();
}

// ---------- 识别 ----------
function switchTab(mode){
  const up=mode==='upload';
  document.getElementById('tabUpload').classList.toggle('active',up);
  document.getElementById('tabCamera').classList.toggle('active',!up);
  document.getElementById('uploadPanel').style.display=up?'block':'none';
  document.getElementById('cameraPanel').style.display=up?'none':'block';
  document.getElementById('predictBtn').style.display=up?'block':'none';
  if(!up) stopCamera();
}
const fileInput=document.getElementById('file'),drop=document.getElementById('drop'),
 preview=document.getElementById('preview'),hint=document.getElementById('hint');
fileInput.addEventListener('change',e=>{if(e.target.files[0])loadFile(e.target.files[0]);});
drop.addEventListener('dragover',e=>e.preventDefault());
drop.addEventListener('drop',e=>{e.preventDefault();if(e.dataTransfer.files[0])loadFile(e.dataTransfer.files[0]);});
function loadFile(f){const r=new FileReader();r.onload=e=>{
 currentDataURL=e.target.result;preview.src=currentDataURL;preview.style.display='block';
 hint.style.display='none';document.getElementById('predictBtn').disabled=false;clearResult();};
 r.readAsDataURL(f);}
function startCamera(){
  if(!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia){toast('需用 localhost/https 打开才可用摄像头');return;}
  navigator.mediaDevices.getUserMedia({video:{facingMode:'environment'}}).then(s=>{
    stream=s;const v=document.getElementById('video');v.srcObject=s;v.style.display='block';
  }).catch(e=>toast('无法打开摄像头：'+e.message));
}
function stopCamera(){if(stream){stream.getTracks().forEach(t=>t.stop());stream=null;}
 document.getElementById('video').style.display='none';}
function snap(){const v=document.getElementById('video');if(!v.videoWidth){toast('请先开启摄像头');return;}
 const c=document.getElementById('canvas');c.width=v.videoWidth;c.height=v.videoHeight;
 c.getContext('2d').drawImage(v,0,0);currentDataURL=c.toDataURL('image/jpeg',.9);doPredict();}
function clearResult(){document.getElementById('result').innerHTML=
 '<div class="placeholder"><div class="ic">✨</div><div>识别结果会显示在这里</div></div>';}
function doPredict(){
  if(!currentDataURL)return;
  document.getElementById('predictBtn').disabled=true;
  document.getElementById('result').innerHTML='<div class="spin"></div>';
  fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({image:currentDataURL})}).then(r=>r.json()).then(d=>{
    document.getElementById('predictBtn').disabled=false;
    if(!d.success){showErr(d.error);return;}showResult(d);
  }).catch(e=>{document.getElementById('predictBtn').disabled=false;showErr(e.message);});
}
function showErr(m){document.getElementById('result').innerHTML=
 '<div class="placeholder"><div class="ic">⚠️</div><div>识别失败：'+m+'</div></div>';}
let LAST_RESULT=null;
function showResult(d){
  LAST_RESULT=d;
  const mx=Math.max(...d.all.map(a=>a.prob),1);let bars='';
  d.all.slice().sort((a,b)=>b.prob-a.prob).forEach(a=>{
    const win=a.name===d.class;
    bars+=`<div class="bar-row ${win?'win':''}"><div class="bar-label"><span>${a.name}</span><span>${a.prob.toFixed(1)}%</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${(a.prob/mx*100).toFixed(1)}%"></div></div></div>`;
  });
  const low = d.confidence<60 ? '<div class="lowwarn">⚠️ 置信度较低，结果可能不准，建议换张更清晰的图片</div>' : '';
  const opts = d.all.filter(a=>a.name!==d.class).map(a=>
    `<option value="${a.name}">${a.name}</option>`).join('');
  document.getElementById('result').innerHTML=
    `<div class="top-name">${d.class}</div><div class="top-conf">置信度 <b>${d.confidence.toFixed(1)}%</b></div>
     ${low}<div style="text-align:left">${bars}</div>
     <div class="fixbar"><span>识别错了？</span>
       <select id="correctSel">${opts}</select>
       <button class="btn small" onclick="submitFeedback()">提交纠正</button></div>`;
}
function submitFeedback(){
  if(!LAST_RESULT)return;
  const correct=document.getElementById('correctSel').value;
  fetch('/api/feedback',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({pred:LAST_RESULT.class,correct:correct})}).then(r=>r.json()).then(d=>{
    toast(d.success?'感谢反馈，已记录！':d.error);
  });
}

// ---------- 记录 ----------
function loadHistory(){
  fetch('/api/history').then(r=>r.json()).then(d=>{
    const box=document.getElementById('historyBox');
    if(!d.success){box.innerHTML='<div class="notice">'+d.error+'</div>';return;}
    if(!d.history.length){box.innerHTML='<div class="placeholder"><div class="ic">📭</div><div>暂无识别记录</div></div>';return;}
    let rows=d.history.slice().reverse().map(h=>
      `<tr><td>${h.time}</td>${ME.role==='admin'?`<td>${h.user}</td>`:''}<td>${h.class}</td><td>${h.confidence}%</td></tr>`).join('');
    box.innerHTML=`<table><thead><tr><th>时间</th>${ME.role==='admin'?'<th>用户</th>':''}<th>识别结果</th><th>置信度</th></tr></thead><tbody>${rows}</tbody></table>`;
  });
}

// ---------- 管理后台 ----------
function loadAdmin(){
  fetch('/api/admin/stats').then(r=>r.json()).then(d=>{
    if(!d.success)return;
    document.getElementById('statGrid').innerHTML=`
      <div class="stat"><div class="num">${d.user_count}</div><div class="lbl">注册用户数</div></div>
      <div class="stat"><div class="num">${d.total}</div><div class="lbl">累计识别次数</div></div>
      <div class="stat"><div class="num">${d.corrected||0}</div><div class="lbl">被纠正结果数</div></div>
      <div class="stat"><div class="num" style="color:var(--warn)">${d.pending_feedback||0}</div><div class="lbl">待处理反馈</div></div>
      <div class="stat"><div class="num">${d.accuracy}</div><div class="lbl">模型准确率 %</div></div>
      <div class="stat"><div class="num" style="font-size:20px">${d.model||'-'}</div><div class="lbl">模型架构</div></div>
      <div class="stat"><div class="num">${d.epochs}</div><div class="lbl">最佳轮次</div></div>`;
    // 类别统计
    let cb='';const cm=Math.max(...Object.values(d.class_counts),1);
    Object.entries(d.class_counts).forEach(([k,v])=>{
      cb+=`<div class="bar-row"><div class="bar-label"><span>${k}</span><span>${v} 次</span></div>
        <div class="bar-track"><div class="bar-fill" style="width:${(v/cm*100)}%"></div></div></div>`;
    });
    document.getElementById('classStatBox').innerHTML=cb||'<div class="notice">暂无数据</div>';
    // 数据集
    let dt='<table><thead><tr><th>类别</th><th>训练集</th><th>测试集</th></tr></thead><tbody>';
    Object.keys(d.class_counts).forEach(c=>{
      const tr=(d.dataset.train||{})[c]??'-', te=(d.dataset.test||{})[c]??'-';
      dt+=`<tr><td>${c}</td><td>${tr}</td><td>${te}</td></tr>`;
    });
    document.getElementById('datasetBox').innerHTML=dt+'</tbody></table>';
  });
  loadUsers();
  loadFeedback();
  document.getElementById('fbCount').textContent='加载中...';
  fetch('/api/admin/stats').then(r=>r.json()).then(d=>{
    if(d.success) document.getElementById('fbCount').textContent=(d.pending_feedback||0)+' 待处理';
  });
}
function loadUsers(){
  fetch('/api/admin/users').then(r=>r.json()).then(d=>{
    if(!d.success)return;
    let rows=d.users.map(u=>`<tr><td>${u.username}</td>
      <td><span class="chip ${u.role}">${u.role==='admin'?'管理员':'用户'}</span></td>
      <td>${u.role==='admin'?'—':`<span class="link" onclick="delUser('${u.username}')">删除</span>`}</td></tr>`).join('');
    document.getElementById('userBox').innerHTML=
      `<table><thead><tr><th>用户名</th><th>角色</th><th>操作</th></tr></thead><tbody>${rows}</tbody></table>`;
  });
}
function addUser(){
  const u=document.getElementById('newUser').value.trim(),p=document.getElementById('newPass').value.trim();
  if(!u||!p){toast('请填写用户名和密码');return;}
  fetch('/api/admin/user/add',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({username:u,password:p})}).then(r=>r.json()).then(d=>{
    toast(d.success?'用户添加成功':d.error);
    if(d.success){document.getElementById('newUser').value='';document.getElementById('newPass').value='';loadUsers();}
  });
}
function delUser(u){
  if(!confirm('确定删除用户 '+u+'？'))return;
  fetch('/api/admin/user/delete',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({username:u})}).then(r=>r.json()).then(d=>{
    toast(d.success?'已删除':d.error);if(d.success)loadUsers();
  });
}

// ---------- 纠错反馈（管理端） ----------
function loadFeedback(){
  fetch('/api/admin/feedback').then(r=>r.json()).then(d=>{
    const box=document.getElementById('feedbackBox');
    if(!d.success){box.innerHTML='<div class="notice">'+d.error+'</div>';return;}
    if(!d.feedback.length){box.innerHTML='<div class="placeholder" style="min-height:120px"><div class="ic">📭</div><div>暂无反馈</div></div>';return;}
    let rows=d.feedback.slice().reverse().map((f,i)=>{
      const idx=d.feedback.length-1-i;
      const tag=f.status==='resolved'?'<span class="chip user">已处理</span>':'<span class="chip admin">待处理</span>';
      const btn=f.status==='resolved'?'—':`<span class="link" onclick="handleFeedback(${idx})">标记已处理</span>`;
      return `<tr><td>${f.time}</td><td>${f.user}</td><td>${f.pred} → <b style="color:var(--ok)">${f.correct}</b></td><td>${tag}</td><td>${btn}</td></tr>`;
    }).join('');
    box.innerHTML=`<table><thead><tr><th>时间</th><th>用户</th><th>纠正内容</th><th>状态</th><th>操作</th></tr></thead><tbody>${rows}</tbody></table>`;
  });
}
function handleFeedback(idx){
  fetch('/api/admin/feedback/handle',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({index:idx})}).then(r=>r.json()).then(d=>{
    toast(d.success?'已标记处理':'操作失败');if(d.success)loadAdmin();
  });
}

// ---------- 个人中心 ----------
function loadProfile(){
  const myHist=(window._myCount!==undefined)?window._myCount:'—';
  document.getElementById('profileBox').innerHTML=`
    <div style="text-align:center;padding:10px 0 20px">
      <div style="font-size:56px">👤</div>
      <div style="font-size:22px;font-weight:700;margin-top:8px">${ME.username}</div>
      <span class="chip ${ME.role}" style="margin-top:8px;display:inline-block">${ME.role==='admin'?'管理员':'普通用户'}</span>
    </div>
    <table><tbody>
      <tr><td>用户名</td><td>${ME.username}</td></tr>
      <tr><td>账号角色</td><td>${ME.role==='admin'?'管理员（含后台权限）':'普通用户'}</td></tr>
      <tr><td>头像</td><td>默认头像</td></tr>
    </tbody></table>
    <button class="btn ghost" onclick="go('history')">查看我的识别记录</button>`;
  // 请求个人统计
  fetch('/api/history').then(r=>r.json()).then(d=>{
    if(d.success){
      const box=document.getElementById('profileBox');
      box.querySelector('tbody').insertAdjacentHTML('beforeend',
        `<tr><td>我的识别次数</td><td>${d.history.length} 次</td></tr>`);
    }
  });
}
function changePassword(){
  const old=document.getElementById('oldPass').value;
  const p1=document.getElementById('newPass1').value;
  const p2=document.getElementById('newPass2').value;
  const err=document.getElementById('pwErr');
  if(!old||!p1){err.textContent='请填写完整';return;}
  if(p1!==p2){err.textContent='两次输入的新密码不一致';return;}
  err.textContent='';
  fetch('/api/change-password',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({old:old,new:p1})}).then(r=>r.json()).then(d=>{
    if(!d.success){err.textContent=d.error;return;}
    toast('密码修改成功');
    document.getElementById('oldPass').value='';
    document.getElementById('newPass1').value='';
    document.getElementById('newPass2').value='';
  });
}
</script>
</body>
</html>
"""


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"\n✅ 服务已启动： http://{HOST}:{PORT}", flush=True)
    print("   管理员 admin/123456 ｜ 普通用户 user/123456", flush=True)
    print("   按 Ctrl+C 停止\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止", flush=True)
        server.shutdown()


if __name__ == "__main__":
    main()
