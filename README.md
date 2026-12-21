---
title: Diabetes Risk & Care Assistant
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Diabetes Risk & Care Assistant

An educational prototype combining a **3-tier XGBoost diabetes risk screening model** with a **grounded RAG medical study assistant** (`all-MiniLM-L6-v2` + `FAISS` + `Qwen/Qwen2.5-0.5B-Instruct`).

## Architecture

- **Frontend**: Streamlit (`frontend/app.py`) served on port `7860`.
- **Backend**: FastAPI (`api/app.py`) running internally on `127.0.0.1:8000` with:
  - `GET /health` — API health check
  - `POST /predict` — Class-weighted XGBoost risk tier prediction (`Low`, `Medium`, `High`)
  - `POST /ask-assistant` — Grounded Q&A over `data/approved_medical_edu.md`
- **Startup**: `start.sh` launches FastAPI, waits for `/health` to pass, then starts Streamlit and monitors both processes.
- **Pre-cached models**: Embedding and LLM weights are downloaded into the Docker image cache at build time for fast container startups.

## Local Docker Run

```bash
docker build -t diabetes-risk-assistant .
docker run --rm -p 7860:7860 diabetes-risk-assistant
```

Then open `http://localhost:7860`.

## Disclaimer

This application is strictly for **educational and prototyping purposes**. It does not provide medical diagnoses, prescriptions, dosages, or personalized clinical advice.
