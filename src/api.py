from fastapi import FastAPI
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
import pathlib

from .schemas import DecideRequest, DecideResponse, OfferDecision
from .train import load_training_data, fit_models
from .decision_engine import decide_offers_batch

app = FastAPI(title="AI-Pass Decision Engine", version="0.1.0")

# Serve static index.html at /
STATIC_DIR = pathlib.Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

MODELS = None


@app.on_event("startup")
def _startup():
    global MODELS
    df = load_training_data("data/sample_offers.csv")
    MODELS = fit_models(df)


@app.get("/", response_class=HTMLResponse)
def root():
    # Serve static/index.html
    index_path = STATIC_DIR / "index.html"
    content = index_path.read_text(encoding="utf-8")
    return HTMLResponse(content=content)


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": MODELS is not None}


@app.post("/decide", response_model=DecideResponse)
def decide(req: DecideRequest):
    overall, per_offer = decide_offers_batch(MODELS, req.offers, req.policy)

    offer_results = [
        OfferDecision(
            offer_id=x["offer_id"],
            decision=x["decision"],
            confidence=x["confidence"],
            reasons=x["reasons"],
            evidence=x["evidence"],
            recommended_next_action=x["recommended_next_action"],
        )
        for x in per_offer
    ]

    resp = DecideResponse(
        decision=overall["decision"],
        chosen_offer_id=overall.get("chosen_offer_id", None),
        reasons=overall["reasons"],
        evidence=overall["evidence"],
        confidence=overall["confidence"],
        recommended_next_action=overall["recommended_next_action"],
        offer_results=offer_results,
    )
    return JSONResponse(content=resp.model_dump())
