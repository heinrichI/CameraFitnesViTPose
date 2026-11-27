@echo off
rem ============================================================
rem  Запуск приложения: CameraFitnes (ViTPose + RT-DETR + Arduino)
rem  Использует .venv проекта; веса моделей берутся из models\
rem  ВАЖНО: в строках echo не должно быть скобок — cmd ломается
rem ============================================================
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo ОШИБКА: виртуальное окружение .venv не найдено.
    echo Создайте его согласно README.md:
    echo   py -3.12 -m venv .venv
    echo   .venv\Scripts\python -m pip install -r requirements.txt
    echo   .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
    pause
    exit /b 1
)

echo Запуск main.py. При первом запуске модели загружаются 6-25 c и инициализируется CUDA...
".venv\Scripts\python.exe" main.py

if errorlevel 1 (
    echo.
    echo Приложение завершилось с ошибкой, код %errorlevel%.
    pause
)