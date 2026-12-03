@echo off
chcp 936 >nul
cd /d "%~dp0logic"
title 法律咨询 Agent - 真实模式（消耗 API 余额）

set "PY=python"
where %PY% >nul 2>&1 || set "PY=D:\Python\python.exe"

echo.
echo   真实模式：会调用 DeepSeek API，按用量计费。
echo   一次完整问答通常 3-10 次调用，约 40-110 秒。
echo.
set "ANS="
set /p ANS=确认继续请输入 y，其他键退出：
if /i not "%ANS%"=="y" exit /b 0

set "URLFILE=.data\web_url.txt"
del "%URLFILE%" >nul 2>&1

echo.
echo   正在启动真实模式服务...
echo   稍后会自动打开浏览器，本窗口会自动关闭。
echo.

start "法律咨询Agent服务" /min "%PY%" web_app.py --no-browser

set /a N=0
:wait
if exist "%URLFILE%" goto goturl
set /a N=N+1
if %N% GEQ 40 goto timeout
ping -n 2 127.0.0.1 >nul
goto wait

:goturl
set "URL="
set /p URL=<"%URLFILE%"
if defined URL start "" "%URL%"
echo   已打开浏览器：%URL%
echo.
echo   服务在后台最小化的「法律咨询Agent服务」窗口运行。
echo   用完请到任务栏找到该窗口，关闭它即停止服务。
ping -n 4 127.0.0.1 >nul
exit /b 0

:timeout
echo.
echo   启动超时（40 秒）。请检查上方是否有报错，或手动运行：
echo   "%PY%" web_app.py
pause
exit /b 1
