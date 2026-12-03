FROM node:24-bookworm-slim AS ui
WORKDIR /build
COPY package*.json ./
RUN npm ci
COPY app app
COPY public public
COPY next.config.mjs postcss.config.mjs tailwind.config.js tsconfig.json ./
RUN npm run build
FROM python:3.11-slim
WORKDIR /srv/fieldwork
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend backend
COPY migrations migrations
COPY alembic.ini .
COPY resources resources
COPY --from=ui /build/out out
RUN useradd --create-home fieldwork && mkdir var && chown fieldwork var
USER fieldwork
EXPOSE 8974
CMD ["python","-m","uvicorn","backend.main:app","--host","0.0.0.0","--port","8974"]
