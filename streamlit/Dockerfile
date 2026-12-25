FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY streamlit/requirements.txt ./streamlit_req.txt
COPY backend/requirements.txt ./backend_req.txt
RUN pip install --no-cache-dir -r streamlit_req.txt -r backend_req.txt

COPY backend/ ./backend/
COPY streamlit/ ./streamlit/

WORKDIR /app/streamlit

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
