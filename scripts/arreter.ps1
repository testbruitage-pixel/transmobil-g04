# Arrête l'API (port 8000) et le tableau de bord (port 8501) de TransMobil.
foreach ($port in 8000, 8501) {
    Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
        ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
}
Add-Type -AssemblyName PresentationFramework
[System.Windows.MessageBox]::Show("TransMobil est arrêté.", "TransMobil") | Out-Null
