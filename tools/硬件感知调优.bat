@echo off
setlocal
set "ROOT=%~dp0.."
if exist "%ROOT%\build\release\qwenedge-autotune.exe" (
    "%ROOT%\build\release\qwenedge-autotune.exe" %*
    exit /b %ERRORLEVEL%
)
if exist "%ROOT%\build\qwenedge-autotune.exe" (
    "%ROOT%\build\qwenedge-autotune.exe" %*
    exit /b %ERRORLEVEL%
)
if exist "%ROOT%\build\Release\qwenedge-autotune.exe" (
    "%ROOT%\build\Release\qwenedge-autotune.exe" %*
    exit /b %ERRORLEVEL%
)
echo [Error] qwenedge-autotune.exe not found. Build with: cmake --build build --target qwenedge-autotune 1>&2
exit /b 1
