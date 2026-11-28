@echo off
chcp 65001 >nul
title Pokemon FireRed AI - Simulacao e Painel
cd /d "%~dp0"
echo [pokefirered-ai] Iniciando treinamento PPO e painel web em http://127.0.0.1:8765 ...
start "" cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:8765"
python -m pokeai.train --stage 1 --total-steps 5000000 --port 8765
if errorlevel 1 (
    echo.
    echo [ERRO] A simulacao encerrou com erro.
    pause
)
