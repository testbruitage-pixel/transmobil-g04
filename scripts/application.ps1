# TransMobil comme une application de bureau : l'API et le tableau de bord tournent en arrière-plan,
# sans fenêtre de console, et l'interface s'ouvre dans sa propre fenêtre.
# Usage : raccourci « TransMobil » du Bureau (voir scripts\installer_raccourcis.ps1)
#         powershell -ExecutionPolicy Bypass -File scripts\application.ps1 [-SansFenetre]
param([switch]$SansFenetre)

$ErrorActionPreference = "Stop"
$racine = Split-Path -Parent $PSScriptRoot
Set-Location $racine
$env:PYTHONPATH = Join-Path $racine "src"
$env:PYTHONIOENCODING = "utf-8"
$journaux = Join-Path $racine "logs"
New-Item -ItemType Directory -Force $journaux | Out-Null

function Repond($url) {
    try { Invoke-WebRequest $url -UseBasicParsing -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}

function Attendre($url, $secondes) {
    for ($i = 0; $i -lt $secondes; $i++) { if (Repond $url) { return $true }; Start-Sleep 1 }
    return $false
}

# Premier lancement : données nettoyées et calibration (les modèles d'A doivent exister dans artifacts\)
if (-not (Test-Path (Join-Path $racine "data\processed\transmobil_trips_2025_01_09_clean.parquet"))) {
    python -m transmobil.data.dataset *> (Join-Path $journaux "initialisation.log")
}
if (-not (Test-Path (Join-Path $racine "artifacts\conformal\service.pkl"))) {
    python -m transmobil.conformal.pipeline all *>> (Join-Path $journaux "initialisation.log")
}

if (-not (Repond "http://127.0.0.1:8000/health")) {
    Start-Process python -WindowStyle Hidden -WorkingDirectory $racine `
        -ArgumentList "-m", "uvicorn", "transmobil.api.main:app", "--host", "127.0.0.1", "--port", "8000" `
        -RedirectStandardOutput (Join-Path $journaux "api.log") -RedirectStandardError (Join-Path $journaux "api_erreurs.log")
}
if (-not (Repond "http://127.0.0.1:8501")) {
    Start-Process python -WindowStyle Hidden -WorkingDirectory $racine `
        -ArgumentList "-m", "streamlit", "run", "dashboard\app.py", "--server.port", "8501", "--server.address", "127.0.0.1" `
        -RedirectStandardOutput (Join-Path $journaux "interface.log") -RedirectStandardError (Join-Path $journaux "interface_erreurs.log")
}

$pret = (Attendre "http://127.0.0.1:8501" 90)
if ($SansFenetre) { exit 0 }
if (-not $pret) {
    Add-Type -AssemblyName PresentationFramework
    [System.Windows.MessageBox]::Show("Le tableau de bord TransMobil n'a pas démarré. Voir le dossier logs.", "TransMobil") | Out-Null
    exit 1
}

# Fenêtre d'application (sans barre d'adresse) ; à défaut, le navigateur par défaut
$edge = @("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
          "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($edge) {
    Start-Process $edge -ArgumentList "--app=http://localhost:8501", "--window-size=1440,920"
} else {
    Start-Process "http://localhost:8501"
}
