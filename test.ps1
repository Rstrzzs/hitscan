$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
& .\.venv\Scripts\python.exe -X utf8 -m pytest tests -q
if ($LASTEXITCODE -ne 0) { throw 'Проверки Python завершились ошибкой.' }
Push-Location frontend
try { npm run build; if ($LASTEXITCODE -ne 0) { throw 'Ошибка сборки интерфейса.' } } finally { Pop-Location }
