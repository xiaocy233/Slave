$root = Split-Path -Parent $PSScriptRoot
$candidates = @(
    (Join-Path $root 'build\release\slave-autotune.exe'),
    (Join-Path $root 'build\slave-autotune.exe'),
    (Join-Path $root 'build\Release\slave-autotune.exe'),
    (Join-Path $root 'build\release\slave-autotune'),
    (Join-Path $root 'build\slave-autotune')
)
$exe = $candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $exe) {
    Write-Error "未找到 slave-autotune 可执行文件，请先运行: cmake --build build\release --target slave-autotune"
    exit 1
}
& $exe @args
exit $LASTEXITCODE
