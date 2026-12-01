FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# train the production models while building so the image can serve predictions right away
RUN python model.py

EXPOSE 8080
CMD ["python", "app.py"]
