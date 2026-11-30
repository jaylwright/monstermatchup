# Stage 1: Build the MonsterMatchup React/Vite frontend
FROM node:22-slim AS frontend-build
WORKDIR /app/frontend
COPY frontend/package.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# Stage 2: Lightweight Python 3.14 FastAPI + ML runtime (matches trained model & wheels)
FROM python:3.14-slim
WORKDIR /app

# libgomp1 is required by LightGBM on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Install runtime dependencies
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# Copy backend code, trained model, and ONLY compact runtime data files (not raw PBP)
COPY backend/api.py ./backend/api.py
COPY backend/storage.py ./backend/storage.py
COPY backend/pipeline ./backend/pipeline
COPY backend/models ./backend/models
COPY backend/data/latest_team_state.parquet ./backend/data/latest_team_state.parquet
COPY backend/data/latest_players.parquet ./backend/data/latest_players.parquet
COPY backend/data/qb_depth.parquet ./backend/data/qb_depth.parquet
COPY backend/data/historical_predictions.parquet ./backend/data/historical_predictions.parquet
COPY backend/data/schedule_2026.parquet ./backend/data/schedule_2026.parquet
COPY backend/data/stats_catalog.json ./backend/data/stats_catalog.json

# Copy built frontend into /app/frontend/dist (auto-served by FastAPI)
COPY --from=frontend-build /app/frontend/dist ./frontend/dist

ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
