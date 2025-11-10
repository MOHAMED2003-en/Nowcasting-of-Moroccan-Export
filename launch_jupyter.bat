@echo off
cd /d "d:\Nowcasting Morroccan Export - V2"
call .venv\Scripts\activate.bat
echo.
echo ========================================
echo   Jupyter Lab - Nowcasting Morocco
echo ========================================
echo.
echo Ouverture de Jupyter Lab...
echo Appuyez sur Ctrl+C pour arreter
echo.
jupyter lab --notebook-dir="."

