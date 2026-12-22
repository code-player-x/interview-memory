<#
.SYNOPSIS
    启动「面试八股文」电脑端服务并自动配置手机端同步。
.DESCRIPTION
    - 默认仅绑定 127.0.0.1:8000（配合 USB adb reverse，安全默认值）；
    - 加 -Lan 参数时监听 0.0.0.0:8000，供同 Wi-Fi 局域网或 Tailscale 异地组网直连。
#>
param(
    [switch]$Lan,
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

$BindHost = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }

Write-Host "=== 面试八股文 · 多端同步服务 ===" -ForegroundColor Cyan
Write-Host "监听地址: http://${BindHost}:${Port}"

# 若已安装 ADB 且手机已连线，自动打通 USB 端口转发
$AdbCandidates = @(
    "D:\Android\Sdk\platform-tools\adb.exe",
    "$env:ANDROID_HOME\platform-tools\adb.exe",
    "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe"
)
$AdbExe = $AdbCandidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
if (-not $AdbExe) {
    $found = Get-Command adb -ErrorAction SilentlyContinue
    if ($found) { $AdbExe = $found.Source }
}

if ($AdbExe) {
    try {
        $devOut = & $AdbExe devices 2>$null
        if ($devOut -match "\tdevice$") {
            & $AdbExe reverse "tcp:$Port" "tcp:$Port" | Out-Null
            Write-Host "[USB 调试] 已打通 adb reverse tcp:$Port -> tcp:$Port（手机填 http://127.0.0.1:$Port）" -ForegroundColor Green
        }
    } catch {
        Write-Host "[USB 调试] 未检测到已授权设备，跳过 adb reverse" -ForegroundColor Yellow
    }
}

if ($Lan) {
    $ips = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object {
            $_.IPAddress -notlike "127.*" -and
            $_.IPAddress -notlike "169.254.*" -and
            $_.PrefixOrigin -ne "WellKnown"
        } |
        Select-Object -ExpandProperty IPAddress -Unique
    if ($ips) {
        Write-Host "[Wi-Fi / Tailscale] 手机 App「设置 -> 多端同步」可填写以下地址之一：" -ForegroundColor Green
        foreach ($ip in $ips) {
            Write-Host "  http://${ip}:${Port}"
        }
    }
    Write-Host "提示：公网或不可信网络请在 .env 中配置 APP_AUTH_USER 与 APP_AUTH_PASSWORD。" -ForegroundColor Yellow
} else {
    Write-Host "提示：如需拔掉数据线在同 Wi-Fi / Tailscale 下同步，请运行：.\scripts\start_mobile_sync.ps1 -Lan" -ForegroundColor DarkGray
}

Set-Location $RepoRoot
& $PythonExe -m uvicorn backend.app:app --host $BindHost --port $Port
