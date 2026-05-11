@echo off
chcp 65001 >nul
echo ========================================
echo  Modem RAG 知识库系统 - 启动脚本
echo ========================================
echo.

REM 检查虚拟环境
if not exist "venv\Scripts\activate.bat" (
    echo [1/3] 创建虚拟环境...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo ❌ Python 虚拟环境创建失败，请确保 Python 3.10+ 已安装
        pause
        exit /b 1
    )
) else (
    echo [1/3] 虚拟环境已存在
)

REM 激活虚拟环境
echo [2/3] 激活虚拟环境并安装依赖...
call venv\Scripts\activate.bat

pip install -r requirements.txt -q
if %errorlevel% neq 0 (
    echo ⚠️  依赖安装可能未完全成功
)

REM 检查 .env 配置
if not exist ".env" (
    echo ⚠️  .env 文件不存在，请复制 .env 模板并填入 API Key
    echo     copy .env .env.local
    echo     然后编辑 .env.local 填入 OPENCLAW_API_KEY
)

REM 启动
echo.
echo [3/3] 启动 Streamlit Web UI...
echo.
echo 浏览器将自动打开: http://localhost:8501
echo.
streamlit run src/web_ui.py

pause
