$root = Split-Path -Parent $PSScriptRoot
$candidates = @(
    (Join-Path $root 'build\release\qwenedge-autotune.exe'),
    (Join-Path $root 'build\qwenedge-autotune.exe'),
    (Join-Path $root 'build\Release\qwenedge-autotune.exe'),
    (Join-Path $root 'build\release\qwenedge-autotune'),
    (Join-Path $root 'build\qwenedge-autotune')
)
$exe = $candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $exe) {
    Write-Error "未找到 qwenedge-autotune 可执行文件，请先运行: cmake --build build\release --target qwenedge-autotune"
    exit 1
}
& $exe @args
exit $LASTEXITCODE
