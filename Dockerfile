FROM node:22-slim AS frontend
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY backend ./backend
COPY data/knowledge.json data/rag_eval.json ./data/
COPY reports ./reports
COPY artifacts/intent.joblib ./artifacts/intent.joblib
COPY --from=frontend /ui/dist ./frontend/dist
RUN useradd -m supportiq && mkdir -p /app/var && chown -R supportiq:supportiq /app
USER supportiq
EXPOSE 8000
CMD ["uvicorn","supportiq.api:app","--app-dir","backend","--host","0.0.0.0","--port","8000"]
