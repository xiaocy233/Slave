@echo off
setlocal
set "ROOT=%~dp0.."
if exist "%ROOT%\build\release\slave-autotune.exe" (
    "%ROOT%\build\release\slave-autotune.exe" %*
    exit /b %ERRORLEVEL%
)
if exist "%ROOT%\build\slave-autotune.exe" (
    "%ROOT%\build\slave-autotune.exe" %*
    exit /b %ERRORLEVEL%
)
if exist "%ROOT%\build\Release\slave-autotune.exe" (
    "%ROOT%\build\Release\slave-autotune.exe" %*
    exit /b %ERRORLEVEL%
)
echo [Error] slave-autotune.exe not found. Build with: cmake --build build --target slave-autotune 1>&2
exit /b 1
