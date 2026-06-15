@echo off
setlocal
cd /d "%~dp0"
echo ================================================
echo GeoFusion3D V1.0 Windows 启动脚本
echo ================================================

where python >nul 2>nul
if errorlevel 1 (
  echo 未检测到 Python，请先安装 Python 3.11 或更高版本。
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo 正在创建虚拟环境...
  python -m venv .venv
)

call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
pip install -r requirements.txt

echo 正在启动 GeoFusion3D...
streamlit run app.py
pause

