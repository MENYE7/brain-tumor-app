# Image Docker pour Hugging Face Spaces, Render, Railway ou Google Cloud Run.
# (Vercel n'exécute PAS d'images Docker : pour Vercel, utilisez le dossier public/.)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Utilisateur non-root (exigé par Hugging Face Spaces)
RUN useradd -m -u 1000 user
WORKDIR /app

# PyTorch version CPU : ~200 Mo au lieu de plusieurs Go pour la version CUDA
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=user . .
USER user

# Render / Cloud Run fournissent $PORT ; Hugging Face utilise app_port (8501, voir README.md)
ENV PORT=8501
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",8501)}/_stcore/health')" || exit 1
CMD streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true --server.enableXsrfProtection=false
