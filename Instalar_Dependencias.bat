@echo off
chcp 65001 >nul
title Instalador - Laboratorio Visual de Machine Learning

echo ============================================================================
echo   INSTALADOR: LABORATORIO VISUAL DE MACHINE LEARNING
echo ============================================================================
echo.

cd /d "%~dp0"

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] No se encontro Python en el sistema.
    echo Instala Python 3.10+ desde https://www.python.org/downloads/
    echo y asegurate de marcar la casilla "Add Python to PATH".
    echo.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] Creando entorno virtual local (.venv)...
    python -m venv .venv
    if %errorlevel% neq 0 (
        echo [ERROR] No se pudo crear el entorno virtual.
        pause
        exit /b 1
    )
) else (
    echo [1/2] Entorno virtual (.venv) ya existe. Continuando...
)

echo [2/2] Instalando librerias necesarias (requirements.txt)...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>nul
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Ocurrio un problema instalando las dependencias.
    pause
    exit /b 1
)

echo.
echo ============================================================================
echo   LISTO! Instalacion completada correctamente.
echo   Ahora puedes hacer doble clic en: Iniciar_Laboratorio_ML.vbs
echo ============================================================================
echo.
pause
