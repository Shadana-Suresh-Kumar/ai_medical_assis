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

## Deployment

### Streamlit Community Cloud (recommended, free)
1. Push this repository to GitHub (excluding `.env` and `.streamlit/secrets.toml`).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and create a new app:
   - **Main file path**: `frontend/app.py`
   - **Python version**: `3.12` (under Advanced settings)
3. *(Optional)* Add secrets under **Settings → Secrets** for LLM-phrased RAG replies via Hugging Face Inference Providers:
   ```toml
   APP_MODE = "standalone"
   HF_TOKEN = "hf_your_token_here"
   ```
   Without `HF_TOKEN`, the assistant still works using grounded extractive retrieval from `data/approved_medical_edu.md`.

### Local FastAPI + Streamlit Mode
```bash
pip install -r requirements-api.txt
uvicorn api.app:app --reload --port 8000
streamlit run frontend/app.py
```

### Local Docker Run

```bash
docker build -t diabetes-risk-assistant .
docker run --rm -p 7860:7860 diabetes-risk-assistant
```

Then open `http://localhost:7860`.

## Disclaimer

This application is strictly for **educational and prototyping purposes**. It does not provide medical diagnoses, prescriptions, dosages, or personalized clinical advice.
