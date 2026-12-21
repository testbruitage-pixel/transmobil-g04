# Crée les raccourcis « TransMobil » et « Arrêter TransMobil » sur le Bureau.
$racine = Split-Path -Parent $PSScriptRoot
$shell = New-Object -ComObject WScript.Shell
$bureau = [Environment]::GetFolderPath("Desktop")
$icone = Join-Path $racine "dashboard\static\transmobil.ico"

function Raccourci($chemin, $script, $description) {
    $r = $shell.CreateShortcut($chemin)
    $r.TargetPath = "powershell.exe"
    $r.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$script`""
    $r.WorkingDirectory = $racine
    $r.IconLocation = $icone
    $r.Description = $description
    $r.Save()
}

Raccourci (Join-Path $bureau "TransMobil.lnk") (Join-Path $PSScriptRoot "application.ps1") `
    "Démarre TransMobil (API + tableau de bord) et ouvre l'application"
Raccourci (Join-Path $bureau "Arrêter TransMobil.lnk") (Join-Path $PSScriptRoot "arreter.ps1") `
    "Arrête TransMobil"
Write-Host "Raccourcis créés sur le Bureau." -ForegroundColor Green
