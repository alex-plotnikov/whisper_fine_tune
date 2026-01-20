## FineTune модель + notebook

Для тюнинга использовался датасет от Сбера GOLOS
https://github.com/sberdevices/golos/#audio-files-in-opus-format

А также преобученная модель Whisper
https://github.com/openai/whisper

##  Версия Python 3.12

## Выкачивание репы

```powershell
git clone https://github.com/alex-plotnikov/whisper_fine_tune.git
cd whisper_finetune

git lfs pull
```

##  Установка окружения (Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Проверь, что CUDA доступна:

```python
import torch

print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
```

## Запуск Backend (FastAPI)

```powershell
cd app\backend
uvicorn app:app --host 0.0.0.0 --port 8000
```

## Запуск Frontend (Streamlit)

```powershell
cd app\frontend
streamlit run streamlit_app.py
```