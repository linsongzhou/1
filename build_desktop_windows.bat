@echo off
setlocal
cd /d "%~dp0"
echo ================================================
echo GeoFusion3D V2.0 桌面版打包脚本
echo ================================================

where python >nul 2>nul
if errorlevel 1 (
  echo 未检测到 Python，请先安装 Python 3.11 或更高版本。
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
)

call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
pip install -r requirements-desktop.txt
pip install pyinstaller

pyinstaller ^
  --noconfirm ^
  --windowed ^
  --name GeoFusion3D_Desktop ^
  --add-data "config;config" ^
  --add-data "data;data" ^
  --add-data "docs;docs" ^
  desktop_app.py

echo 打包完成后请查看 dist\GeoFusion3D_Desktop\
pause

