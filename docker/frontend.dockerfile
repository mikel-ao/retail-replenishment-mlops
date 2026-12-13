# El frontend solo habla con la API por HTTP: imagen ligera, sin modelos ni librerías de ML.
FROM python:3.11-slim
RUN pip install --no-cache-dir "streamlit==1.68.0" "pandas<3" requests
WORKDIR /app/frontend
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.gatherUsageStats=false"]
