"""
Kenya's Trivia card service.

  POST /generate_card     body: {} or {"lobby_id": "abc"}   ->  {"words": [ {word, alias, hint} x 10 ]}
  GET  /health

Run (from the project root):
  CKPT=model/best_cards_fp16.pt DATA=data/corpus SERVICE_TOKEN=<secret> uvicorn service.app:app --host 127.0.0.1 --port 8000
Without CKPT the service still works (cards are drawn from the verified pool only), so the Django
backend can be wired up before training finishes.

Settings (environment variables):
  SERVICE_TOKEN    shared secret (required): POST /generate_card needs "Authorization: Bearer <secret>".
                   The Django backend sends it when its MODEL_SERVER_TOKEN has the same value.
  SERVICE_ALLOW_NO_TOKEN  set to 1 to start without a token anyway (a quick try on 127.0.0.1 only).
  MAX_CONCURRENT   cards built at once (default 2). Further requests get 503 at once, so the
                   backend's worker retries instead of waiting out its timeout.
  SERVICE_DOCS     set to 1 to show the interactive /docs page (off by default).
"""
import hmac
import os
import sys
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import Engine  # noqa: E402

SERVICE_TOKEN = os.environ.get("SERVICE_TOKEN", "")
if not SERVICE_TOKEN and os.environ.get("SERVICE_ALLOW_NO_TOKEN", "") != "1":
    # Checked before the model loads, so the mistake shows at once.
    raise SystemExit(
        "SERVICE_TOKEN is not set, so anyone who can reach this port could request cards.\n"
        "Set SERVICE_TOKEN to a long random secret (the backend's MODEL_SERVER_TOKEN must match),\n"
        "or set SERVICE_ALLOW_NO_TOKEN=1 for a quick local try on 127.0.0.1."
    )

ROOT = Path(__file__).resolve().parent.parent
engine = Engine(
    data_dir=os.environ.get("DATA", str(ROOT / "data" / "corpus")),
    ckpt=os.environ.get("CKPT") or None,
    tokenizer=os.environ.get("TOKENIZER") or None,
    tier=os.environ.get("TIER", "serving"),
    pool_size=int(os.environ.get("POOL_SIZE", "0")),
    temperature=float(os.environ.get("GEN_TEMP", "0.7")),
)

BUSY = threading.BoundedSemaphore(max(1, int(os.environ.get("MAX_CONCURRENT", "2"))))
SHOW_DOCS = os.environ.get("SERVICE_DOCS", "") == "1"

app = FastAPI(
    title="Kenya's Trivia card service",
    docs_url="/docs" if SHOW_DOCS else None,
    redoc_url="/redoc" if SHOW_DOCS else None,
    openapi_url="/openapi.json" if SHOW_DOCS else None,
)


class CardRequest(BaseModel):
    lobby_id: Optional[str] = None


def _check_token(authorization):
    if not SERVICE_TOKEN:
        return  # started with SERVICE_ALLOW_NO_TOKEN=1
    expected = f"Bearer {SERVICE_TOKEN}"
    if not hmac.compare_digest((authorization or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Missing or wrong service token.")


@app.post("/generate_card")
def generate_card(req: Optional[CardRequest] = None, authorization: Optional[str] = Header(default=None)):
    _check_token(authorization)
    if not BUSY.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Busy. Try again shortly.", headers={"Retry-After": "1"})
    try:
        lobby = req.lobby_id if req and req.lobby_id else None
        card, n_model = engine.build_card(lobby)
    finally:
        BUSY.release()
    # the response body is exactly the Card Contract; diagnostics go in a header
    return JSONResponse(card, headers={"X-Card-Source": f"model={n_model};verified_fill={10 - n_model}"})


@app.get("/health")
def health():
    return {"status": "ok", "verified_words": len(engine.verified), "model_loaded": bool(engine.model),
            "pool_ready": engine.pool_len(), "refill_last_success_seconds": engine.refill_age(),
            **engine.stats_snapshot()}
