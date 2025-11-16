FROM python:3.11-slim

WORKDIR /app

# сначала копируем requirements.txt в контейнер
COPY requirements.txt .

# ставим зависимости
RUN pip install --no-cache-dir -r requirements.txt

# затем копируем код приложения
COPY ./app ./app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
