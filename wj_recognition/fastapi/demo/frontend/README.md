# 文具商品管理系统 · Vue 3 + Axios 前端

对应 `fastapi/demo` 的 FastAPI 接口，实现商品列表的增删改查。

## 结构

```
frontend/
├── index.html                 # HTML 入口文件
├── package.json               # 项目配置文件
├── vite.config.js             # Vite 配置（端口 5173）
└── src/
    ├── main.js                # 主入口文件
    ├── App.vue                # 根组件：模板 + 脚本 + scoped 样式
    └── style.css              # 全局样式
```

`App.vue` 分三部分：

- `<template>`：标题、添加商品按钮、商品列表表格、空状态、弹窗（遮罩 + 表单）
- `<script setup>`：items 数据、弹窗开关、增删改查函数
- `<style scoped>`：只作用于当前组件的样式

## 运行

先启动后端（8000 端口）：

```powershell
cd fastapi\demo
..\..\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

再启动前端（5173 端口）：

```powershell
cd fastapi\demo\frontend
npm install        # 第一次需要
npm run dev
```

浏览器打开 http://localhost:5173

## 接口

| 操作 | 请求 |
|---|---|
| 查询列表 | `GET http://127.0.0.1:8000/items` |
| 新增 | `POST http://127.0.0.1:8000/items` |
| 修改 | `PUT http://127.0.0.1:8000/items/{id}` |
| 删除 | `DELETE http://127.0.0.1:8000/items/{id}` |

## 跨域

FastAPI 的 `main.py` 已加 `CORSMiddleware`，允许 `http://localhost:5173` 访问。
