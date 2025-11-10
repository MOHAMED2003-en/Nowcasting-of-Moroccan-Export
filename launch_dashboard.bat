@echo off
SETLOCAL
cd /d %~dp0
if exist .venv\Scripts\activate.bat (
  call .venv\Scripts\activate.bat
)
python -m pip install -r requirements.txt >nul 2>&1
streamlit run app/nowcast_dashboard.py
ENDLOCAL
