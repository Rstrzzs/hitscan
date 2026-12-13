# HITSCAN — «Увидеть успех до релиза»

Команда **ace**. Kaggle login загрузчика: **rstrzzs**. Режим сдачи: **blend_75** — 75% регуляризованной лог-линейной модели с условным восстановлением пропусков и 25% XGBoost. Проверенный public ROC-AUC: **0,87063**. Цель выше 0,88 пока не достигнута; private score неизвестен.

## Запуск локального предиктора

Windows, PowerShell, Python 3.12 и Node.js 22+. В текущем окружении зависимости установлены:

```powershell
.\start.ps1 -Port 8001
```

[Локальный HITSCAN](http://127.0.0.1:8001), [API](http://127.0.0.1:8001/docs). Только loopback; без хостинга, входа в аккаунт и базы данных. Для остановки — Ctrl+C.

На другом компьютере выполните `.\setup.ps1`. Поместите выданные организаторами train.csv, test.csv и sample_submission_05.csv в data/raw. Исходные данные не включены в GitHub; используйте предоставленный архив. Зависимости закреплены в requirements.lock.txt и frontend/package-lock.json. Обученные артефакты artifacts/delivery уже входят в пакет, запускать поиск или train.ps1 не нужно.

## Воспроизведение CSV

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/notebook.py --execute
```

Создаётся и выполняется notebooks/game_hit_prediction.ipynb. Ноутбук загружает замороженную модель, использует seed 42, выполняет EDA только по train.csv и открывает test.csv исключительно для финального predict_proba и проверки CSV по шаблону. В нём нет поиска моделей, подбора параметров, вызова fit или отправки на Kaggle.

Проверенный submission.csv сохраняется без изменения; результат пишется отдельно в submissions/notebook_reproduced.csv. Оба файла побайтно совпали при проверке. SHA256:

```text
267363f8740d3cadf9ab2b51d57a6a57850691ba6a7115c78aaabec5d8b58ea3
```

Отдельный финальный инференс:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.delivery --output submissions/delivery_reproduced.csv
```

## Проверки и единицы

```powershell
.\test.ps1
.\.venv\Scripts\python.exe -X utf8 scripts/delivery_smoke.py
```




