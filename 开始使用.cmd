@echo off
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1"
if errorlevel 1 (
  echo.
  echo 启动失败。请检查 Conda ssw 环境与项目文件，然后按任意键关闭窗口。
  pause >nul
)
