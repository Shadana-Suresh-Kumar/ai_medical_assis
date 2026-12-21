FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/home/user/.cache/huggingface/sentence_transformers \
    HF_HUB_DISABLE_TELEMETRY=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    API_BASE_URL=http://127.0.0.1:8000 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user && \
    mkdir -p /home/user/.cache/huggingface && \
    chown -R user:user /app /home/user

COPY requirements-api.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir -r requirements-api.txt

USER user

# Pre-download Hugging Face embedding and LLM models into the image cache
RUN python -c "\
from sentence_transformers import SentenceTransformer; \
from transformers import AutoTokenizer, AutoModelForCausalLM; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct'); \
AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')"

COPY --chown=user:user api/ ./api/
COPY --chown=user:user src/ ./src/
COPY --chown=user:user frontend/ ./frontend/
COPY --chown=user:user .streamlit/ ./.streamlit/
COPY --chown=user:user models/xgb_risk_weighted.joblib ./models/xgb_risk_weighted.joblib
COPY --chown=user:user data/approved_medical_edu.md ./data/approved_medical_edu.md
COPY --chown=user:user reports/figures/ ./reports/figures/
COPY --chown=user:user start.sh ./start.sh
RUN chmod +x /app/start.sh

EXPOSE 7860

CMD ["./start.sh"]
