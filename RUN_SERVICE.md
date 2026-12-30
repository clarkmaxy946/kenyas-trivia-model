# Running the card service on your laptop

One-time (Command Prompt, project root):
    pip install -r service\requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

The service listens on port 8000. Run the Django backend on another port (it uses 8001).

## 1. Without a model (works today; cards come from the verified pool)
    set DATA=data\corpus
    set SERVICE_TOKEN=pick-a-long-random-secret
    python -m uvicorn service.app:app --host 127.0.0.1 --port 8000
Point the Django backend at the service's base address, with the same secret, in its `.env`:
    MODEL_SERVER_URL=http://127.0.0.1:8000
    MODEL_SERVER_TOKEN=pick-a-long-random-secret
(The backend adds `/generate_card` itself.)

To try requests by hand, also `set SERVICE_DOCS=1`, open http://127.0.0.1:8000/docs and click
POST /generate_card -> Try it out -> Execute. The docs page is off unless SERVICE_DOCS=1.

## 2. With the trained model (after Kaggle training)
The checkpoint is `model\best_cards_fp16.pt`. Then:
    set DATA=data\corpus
    set CKPT=model\best_cards_fp16.pt
    set POOL_SIZE=8
    set SERVICE_TOKEN=pick-a-long-random-secret
    python -m uvicorn service.app:app --host 127.0.0.1 --port 8000
POOL_SIZE=8 keeps 8 model-proposed cards ready in the background so requests answer fast.
When they run out, a card asks the model directly for at most 10 seconds (MODEL_SECONDS_PER_CARD in
service\engine.py) and takes the rest of its words from the verified list.

## Settings
    SERVICE_TOKEN    shared secret (required; the service will not start without it)
    SERVICE_ALLOW_NO_TOKEN  1 starts it without a token anyway, for a quick local try
    MAX_CONCURRENT   cards built at once (default 2); more requests at once get 503 straight away
    SERVICE_DOCS     1 shows /docs
Keep the service on 127.0.0.1 or a private network: only the Django worker should call it.

## Request / response (the Card Contract)
    POST /generate_card        {}    or    {"lobby_id": "lobby-42"}
    Authorization: Bearer <SERVICE_TOKEN>        (when SERVICE_TOKEN is set)
    -> {"words": [ {"word": "...", "alias": "...", "hint": "..."}  x 10 ]}
With a lobby_id a word is never repeated until the lobby has seen every word in the pool.
Header X-Card-Source shows how many words came from the model vs the verified fill.
401 means a missing or wrong token; 503 means busy, try again.

## Evaluation
    python eval\loadtest.py --users 1 5 10 --requests 10 --token <SERVICE_TOKEN>   (latency table)
    python eval\rating_sheet.py --cards 10 --out eval\ratings.csv   (human ratings)
    python eval\rating_sheet.py --summarise eval\ratings.csv
For the latency table, start the service with a higher MAX_CONCURRENT (e.g. 10), or requests
beyond 2 at once are refused with 503 and counted as failed.

## Checks
    pip install httpx
    python service\check_service.py
The token (401 without it), hidden docs, 503 when busy, 50 simultaneous cards from the shared
pool, six cards at once from a slow model, and a refill thread that survives an error. CI
(.github/workflows/ci.yml) runs it on every push, checks the service refuses to start without a
token, builds the image and asks it for a card.
GET /health shows `refill_last_success_seconds`: a number that keeps growing means the background
refill is stuck (see `refill_errors`).

## Docker
    docker build -t kenyas-trivia .
    docker run -p 127.0.0.1:8000:8000 -e SERVICE_TOKEN=<secret> kenyas-trivia
The image sets CKPT to model/best_cards_fp16.pt itself and runs as an ordinary user. The checkpoint
is git-ignored: copy it into model/ before building. In the backend's docker-compose.yml the
service runs on a private network with no published port, and gets the backend's
MODEL_SERVER_TOKEN as its SERVICE_TOKEN.
