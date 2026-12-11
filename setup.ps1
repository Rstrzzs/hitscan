$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$uvPath = Join-Path $PSScriptRoot 'tools\uv\uv.exe'
if (-not (Test-Path -LiteralPath $uvPath)) {
    New-Item -ItemType Directory -Force tools\uv | Out-Null
    Invoke-WebRequest -Uri 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile tools\uv-download.zip
    Expand-Archive -LiteralPath tools\uv-download.zip -DestinationPath tools\uv -Force
}
& $uvPath python install 3.12
if ($LASTEXITCODE -ne 0) { throw 'Не удалось установить Python 3.12. Проверьте доступ к сети.' }
if (-not (Test-Path .venv\Scripts\python.exe)) { & $uvPath venv --python 3.12 .venv }
& $uvPath pip install --python .venv\Scripts\python.exe -r requirements.lock.txt
if ($LASTEXITCODE -ne 0) { throw 'Не удалось установить Python-зависимости.' }
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) { throw 'Установите Node.js 22+ и повторите setup.ps1.' }
Push-Location frontend
try {
    npm ci
    if ($LASTEXITCODE -ne 0) { throw 'Не удалось установить frontend-зависимости.' }
    npm run build
    if ($LASTEXITCODE -ne 0) { throw 'Сборка интерфейса завершилась ошибкой.' }
} finally { Pop-Location }
Write-Host 'Готово. Поместите предоставленные CSV в data/raw. Замороженная модель уже включена. Запуск: .\start.ps1.'
