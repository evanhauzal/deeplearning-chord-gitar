param(
    [switch]$Monitor
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Runtime = Join-Path $Root '.runtime'
$HealthUrl = 'http://127.0.0.1:8000/api/health'
$PublicUrl = 'https://crestless-trio-relish.ngrok-free.dev'
$NgrokApi = 'http://127.0.0.1:4040/api/tunnels'

New-Item -ItemType Directory -Force -Path $Runtime | Out-Null

function Test-Backend {
    try {
        $health = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 3
        return $health.status -eq 'ok'
    } catch {
        return $false
    }
}

function Resolve-Python {
    $venvPython = Join-Path $Root '.venv\Scripts\python.exe'
    if (Test-Path $venvPython) { return $venvPython }
    $command = Get-Command python -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    throw 'Python tidak ditemukan.'
}

function Resolve-Ngrok {
    $command = Get-Command ngrok -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }

    $packageRoot = Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages'
    $binary = Get-ChildItem $packageRoot -Filter ngrok.exe -Recurse -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($binary) { return $binary.FullName }
    throw 'ngrok tidak ditemukan. Jalankan instalasi ngrok terlebih dahulu.'
}

function Start-Backend {
    if (Test-Backend) { return }

    $python = Resolve-Python
    Start-Process -FilePath $python `
        -ArgumentList @('-m', 'uvicorn', 'backend.main:app', '--host', '127.0.0.1', '--port', '8000') `
        -WorkingDirectory $Root `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $Runtime 'backend.log') `
        -RedirectStandardError (Join-Path $Runtime 'backend-error.log')

    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        Start-Sleep -Seconds 1
        if (Test-Backend) { return }
    }
    throw 'Backend tidak siap setelah 60 detik. Periksa .runtime\backend-error.log.'
}

function Test-Ngrok {
    try {
        $tunnels = Invoke-RestMethod -Uri $NgrokApi -TimeoutSec 3
        return [bool]($tunnels.tunnels | Where-Object { $_.public_url -eq $PublicUrl })
    } catch {
        return $false
    }
}

function Start-Ngrok {
    if (Test-Ngrok) { return }

    Get-Process ngrok -ErrorAction SilentlyContinue | Stop-Process -Force
    $ngrok = Resolve-Ngrok
    Start-Process -FilePath $ngrok `
        -ArgumentList @('http', '8000', '--url', $PublicUrl, '--log', 'stdout') `
        -WorkingDirectory $Root `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $Runtime 'ngrok.log') `
        -RedirectStandardError (Join-Path $Runtime 'ngrok-error.log')

    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        Start-Sleep -Seconds 1
        if (Test-Ngrok) { return }
    }
    throw 'Tunnel ngrok tidak siap setelah 30 detik. Periksa .runtime\ngrok-error.log.'
}

function Ensure-Services {
    Start-Backend
    Start-Ngrok
}

Ensure-Services
Write-Host "Backend aktif: $HealthUrl"
Write-Host "Tunnel permanen: $PublicUrl"

if ($Monitor) {
    while ($true) {
        Start-Sleep -Seconds 15
        try {
            Ensure-Services
        } catch {
            Add-Content -Path (Join-Path $Runtime 'startup-monitor.log') `
                -Value "$(Get-Date -Format o) $($_.Exception.Message)"
        }
    }
}
