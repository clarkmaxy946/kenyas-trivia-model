# Build from the project root:  docker build -t kenyas-trivia .
# Run (reachable from this machine only, with a shared secret the Django backend also has):
#   docker run -p 127.0.0.1:8000:8000 -e SERVICE_TOKEN=<secret> kenyas-trivia
# In the backend's docker-compose.yml it runs on a private network with no published port.
FROM python:3.13-slim
WORKDIR /app
COPY service/requirements.txt /tmp/req.txt
# torch comes from the CPU-only index; the version is pinned in service/requirements.txt.
RUN pip install --no-cache-dir -r /tmp/req.txt --extra-index-url https://download.pytorch.org/whl/cpu
COPY service/ /app/service/
COPY train/cards.py train/model.py train/generate.py train/tokenizer.json /app/train/
COPY data/corpus/entries_*.jsonl /app/data/corpus/
COPY model/ /app/model/
# The checkpoint path is set here, so a run command needs none (only SERVICE_TOKEN).
ENV DATA=/app/data/corpus TOKENIZER=/app/train/tokenizer.json POOL_SIZE=8 CKPT=/app/model/best_cards_fp16.pt
# Run as an ordinary user, not root.
RUN useradd --create-home --uid 10001 cards
USER cards
EXPOSE 8000
# 0.0.0.0 is needed inside the container; limit who can reach it with the -p address above.
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
