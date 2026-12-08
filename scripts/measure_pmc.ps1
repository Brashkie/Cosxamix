# SPDX-License-Identifier: GPL-3.0-or-later
# Graba los contadores del procesador mientras el kernel de V12 (y Q3_K y Q4_K,
# de vara) corren de a uno, en un hilo (DECISIONES §68). Usa wpr y tracerpt,
# que vienen con Windows. Hay que correrlo como administrador:
#
#     powershell -ExecutionPolicy Bypass -File scripts\measure_pmc.ps1
#
# Deja en target\pmc un .etl y un .csv por variante, y resumen.txt.

# Continue y no Stop: en PowerShell 5.1 cualquier linea que wpr escriba en la
# salida de errores cortaria el script; se mira $LASTEXITCODE en su lugar.
$ErrorActionPreference = 'Continue'
$raiz = Split-Path $PSScriptRoot -Parent
Set-Location $raiz

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    Write-Host 'Hace falta una terminal de administrador (Win+X, Terminal (Administrador)).'
    exit 1
}

$exe = Join-Path $raiz 'target\release\examples\measure_v12_kernel.exe'
if (-not (Test-Path $exe)) {
    Write-Host "No esta $exe. Compilalo antes con:"
    Write-Host '    cargo build --release --example measure_v12_kernel'
    exit 1
}

$salida = Join-Path $raiz 'target\pmc'
New-Item -ItemType Directory -Force $salida | Out-Null
$perfil = (Join-Path $PSScriptRoot 'pmc.wprp') + '!Pmc'
$resumen = Join-Path $salida 'resumen.txt'
"Grabado $(Get-Date -Format s)" | Set-Content $resumen -Encoding utf8

# Por si quedo una grabacion abierta de una corrida anterior.
cmd /c 'wpr -cancel >nul 2>&1'

foreach ($v in 'motor', 'chica', 'sin', 'q3k', 'q4k') {
    Write-Host "== $v =="
    $senal = Join-Path $salida "$v.go"
    $log = Join-Path $salida "$v.txt"
    Remove-Item $senal, $log -ErrorAction SilentlyContinue

    $p = Start-Process -FilePath $exe -ArgumentList "--solo=$v", '--segundos=8', "--esperar=$senal" `
        -WorkingDirectory $raiz -NoNewWindow -PassThru -RedirectStandardOutput $log
    # Espera a que termine de preparar (abrir el modelo, cuantizar).
    while (-not $p.HasExited -and -not ((Test-Path $log) -and (Select-String -Path $log -Pattern 'LISTO' -Quiet))) {
        Start-Sleep -Milliseconds 200
    }
    if ($p.HasExited) {
        Write-Host "  el banco termino antes de tiempo:"
        Get-Content $log
        continue
    }

    $msj = wpr -start $perfil -filemode 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  wpr -start fallo ($LASTEXITCODE):"
        $msj | ForEach-Object { Write-Host "    $_" }
        Stop-Process -Id $p.Id -Force
        exit 1
    }
    New-Item -ItemType File $senal | Out-Null
    $p.WaitForExit()
    $etl = Join-Path $salida "$v.etl"
    $msj = wpr -stop $etl 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  wpr -stop fallo ($LASTEXITCODE):"
        $msj | ForEach-Object { Write-Host "    $_" }
        exit 1
    }
    $msj = tracerpt $etl -o (Join-Path $salida "$v.csv") -of CSV -y 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  tracerpt fallo ($LASTEXITCODE):"
        $msj | ForEach-Object { Write-Host "    $_" }
    }

    $linea = (Get-Content $log | Where-Object { $_ -match 'ns por tramo' }) -join ' '
    Write-Host "  $linea"
    "$v $linea" | Add-Content $resumen -Encoding utf8
}

Write-Host ''
Write-Host "Listo. Los archivos quedaron en $salida"
