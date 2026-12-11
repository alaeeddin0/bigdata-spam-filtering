FROM python:3.11-slim

WORKDIR /app
RUN pip install --no-cache-dir streamlit==1.40.0 pandas==2.2.3 pyarrow s3fs==2024.10.0 plotly==5.24.1

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
