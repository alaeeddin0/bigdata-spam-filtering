FROM python:3.11-slim

WORKDIR /app
RUN pip install --no-cache-dir streamlit==1.40.0 pandas pyarrow scikit-learn joblib s3fs

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]