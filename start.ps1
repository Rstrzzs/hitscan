param([int]$Port=8000)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path .venv\Scripts\python.exe)) { throw 'Сначала выполните .\setup.ps1.' }
if (-not (Test-Path artifacts\delivery\blend_75.joblib)) { throw 'Нет замороженной модели blend_75. Восстановите artifacts/delivery из пакета сдачи.' }
if (-not (Test-Path frontend\dist\index.html)) { throw 'Нет сборки интерфейса. Выполните npm --prefix frontend run build.' }
Write-Host "HITSCAN: http://127.0.0.1:$Port ; API: http://127.0.0.1:$Port/docs"
& .\.venv\Scripts\python.exe -X utf8 -m uvicorn backend.main:app --host 127.0.0.1 --port $Port
