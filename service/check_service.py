"""Checks for the card service, without the checkpoint (cards come from the verified pool).

  python service/check_service.py              (from the repository root)

Needs service/requirements.txt (torch is not needed) and httpx for FastAPI's test client.
CI runs it on every push. Exits non-zero if any check fails.
"""
import importlib.util
import json
import logging
import os
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.update({"DATA": str(ROOT / "data" / "corpus"), "SERVICE_TOKEN": "s3cret", "MAX_CONCURRENT": "1"})
for name in ("SERVICE_DOCS", "CKPT", "SERVICE_ALLOW_NO_TOKEN"):
    os.environ.pop(name, None)
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

import service.app as svc  # noqa: E402

client = TestClient(svc.app)
failed = []


def check(name, condition):
    print(("PASS " if condition else "FAIL ") + name)
    if not condition:
        failed.append(name)


# ---- issue 2: only the backend, with the shared token, gets cards ----
check("no token -> 401", client.post("/generate_card", json={}).status_code == 401)
r = client.post("/generate_card", json={}, headers={"Authorization": "Bearer wrong"})
check("wrong token -> 401", r.status_code == 401)
good = {"Authorization": "Bearer s3cret"}
r = client.post("/generate_card", json={"lobby_id": "m1"}, headers=good)
check("right token -> 200 with 10 words", r.status_code == 200 and len(r.json()["words"]) == 10)
check("/docs hidden", client.get("/docs").status_code == 404)
check("/openapi.json hidden", client.get("/openapi.json").status_code == 404)
health = client.get("/health").json()
check("/health works", health["status"] == "ok" and "refill_last_success_seconds" in health)

svc.BUSY.acquire()
r = client.post("/generate_card", json={}, headers=good)
svc.BUSY.release()
check("busy -> 503 at once with Retry-After", r.status_code == 503 and r.headers.get("Retry-After") == "1")

# ---- every card passes the backend's own rules, when the backend repo is checked out beside this one ----
rules_path = ROOT.parent / "kenyas_trivia_backend" / "kenyastrivia" / "cards" / "rules.py"
if rules_path.exists():
    spec = importlib.util.spec_from_file_location("backend_rules", rules_path)
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    problems = []
    for _ in range(30):
        problems += rules.check_card(client.post("/generate_card", json={"lobby_id": "r"}, headers=good).json()["words"])
    check("30 cards pass the backend's check_card", not problems)
else:
    print("SKIP the backend's card rules (kenyas_trivia_backend is not beside this repository)")

# ---- issue 14: the pool, with a fake model ----
eng = svc.engine
entries = eng.verified.entries
eng.model, eng.net, eng.tok, eng.device = True, None, None, "cpu"


def fake_gen(*args):
    picks = random.sample(entries, 12)
    return json.dumps({"words": [{"word": e["word"]} for e in picks]}, separators=(",", ":"))


eng._gen = fake_gen
eng.pool = [eng._propose() for _ in range(5)]
errors, built = [], []


def build():
    try:
        card, _ = eng.build_card(None)
        assert len(card["words"]) == 10
        built.append(1)
    except Exception as exc:
        errors.append(repr(exc))


threads = [threading.Thread(target=build) for _ in range(50)]
for t in threads:
    t.start()
for t in threads:
    t.join()
check("50 simultaneous cards from a shared pool: 50 cards, no errors", len(built) == 50 and not errors)

# ---- several cards at once with an empty pool and a slow model: none waits for all the others ----


def slow_gen(*args):
    time.sleep(0.8)
    return json.dumps({"words": [{"word": e["word"]} for e in random.sample(entries, 4)]}, separators=(",", ":"))


eng._gen, eng.pool, eng.model_seconds = slow_gen, [], 1.0
took, sizes = [], []


def timed_build():
    start = time.monotonic()
    card, _ = eng.build_card(None)
    took.append(time.monotonic() - start)
    sizes.append(len({w["word"] for w in card["words"]}))


threads = [threading.Thread(target=timed_build) for _ in range(6)]
for t in threads:
    t.start()
for t in threads:
    t.join()
# At most the 1.0 s limit plus one proposal already started (0.8 s); without the limit, over 10 s.
check(f"6 cards at once from a slow model: 10 words each, slowest {max(took):.1f} s",
      sizes == [10] * 6 and max(took) < 2.5)

calls = {"n": 0}


def flaky_gen(*args):
    calls["n"] += 1
    if calls["n"] == 1:
        raise RuntimeError("one bad generation")
    return fake_gen()


eng._gen = flaky_gen
eng.pool, eng.pool_size, eng.last_refill = [], 3, None
logging.disable(logging.CRITICAL)
threading.Thread(target=eng._refill_loop, daemon=True).start()
deadline = time.time() + 10
while eng.pool_len() < 3 and time.time() < deadline:
    time.sleep(0.1)
check("the refill thread survives an error and fills the pool",
      eng.pool_len() == 3 and eng.stats_snapshot()["refill_errors"] == 1)
age = client.get("/health").json()["refill_last_success_seconds"]
check("/health shows the refill thread's last success", age is not None and 0 <= age < 5)

print("ALL PASS" if not failed else f"{len(failed)} FAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
