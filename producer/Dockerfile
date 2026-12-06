FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY stream_messages.py .
COPY data ./data
CMD ["python", "-u", "stream_messages.py"]