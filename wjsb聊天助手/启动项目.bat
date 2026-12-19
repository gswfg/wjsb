@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 文具识别系统 - 启动菜单

set "PY=%USERPROFILE%\.workbuddy\binaries\python\versions\3.13.12\python.exe"

:menu
cls
echo =================================================
echo      Web 文具识别聊天助手  启动菜单
echo =================================================
echo.
echo   1  Web 聊天助手（浏览器访问，推荐）
echo   2  准备6类数据（复用旧4类）
echo   3  爬取订书机/杯子图片
echo   4  划分6类数据集
echo   5  按6类重新训练并对比模型
echo   6  图片识别桌面窗口（旧版）
echo   7  摄像头实时识别窗口（旧版）
echo   8  模型切换界面 PyQt5（旧版）
echo   0  退出
echo.
echo   识别类别：订书机/笔/本子/尺子/橡皮/杯子（杯子=非文具）
echo =================================================
set /p choice=  请输入序号后回车：

if "%choice%"=="1" goto web
if "%choice%"=="2" goto prep
if "%choice%"=="3" goto crawl
if "%choice%"=="4" goto split
if "%choice%"=="5" goto train6
if "%choice%"=="6" goto ui
if "%choice%"=="7" goto camera
if "%choice%"=="8" goto pyqt
if "%choice%"=="0" exit
goto menu

:web
echo 正在启动 Web 服务...
start "" http://127.0.0.1:8000
"%PY%" web_app.py
pause
goto menu

:prep
"%PY%" 10.prepare_6class_data.py
pause
goto menu

:crawl
"%PY%" 11.download_stapler_cup.py
pause
goto menu

:split
"%PY%" 12.split_6class.py
pause
goto menu

:train6
echo 开始6类模型对比训练（约 15-30 分钟）...
"%PY%" 13.train_6class.py --epochs 15
pause
goto menu

:ui
start "" "%PY%" 4.classifier_ui.py
goto menu

:camera
start "" "%PY%" 5.classifier_camera_ui.py
goto menu

:pyqt
start "" "%PY%" 9.pyqt5_camera_ui.py
goto menu
