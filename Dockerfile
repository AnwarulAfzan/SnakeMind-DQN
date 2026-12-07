# Headless training / evaluation / dashboard image (no game window inside Docker).
#   docker build -t snakemind .
#   docker run --rm -v "$PWD/runs:/app/runs" snakemind python train.py --episodes 1000 --run-name base
#   docker run --rm -p 8501:8501 -v "$PWD/runs:/app/runs" -v "$PWD/results:/app/results" \
#       snakemind streamlit run dashboard/app.py --server.address=0.0.0.0
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 SDL_VIDEODRIVER=dummy PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

COPY . .
CMD ["python", "train.py", "--episodes", "1000"]
