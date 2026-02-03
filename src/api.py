import pathlib
import time
from typing import Any, Dict, List, Optional
from uuid import uuid4

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .decision_engine import decide_offers_batch
from .file_ingest import convert_files_to_request_json
from .schemas import DecideRequest, DecideResponse, OfferDecision
from .train import fit_models, load_training_data

APP_VERSION = "0.3.0"

app = FastAPI(title="AI-Pass Decision Engine", version=APP_VERSION)

# Serve UI (static/index.html)
STATIC_DIR = pathlib.Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

MODELS = None

# Very small in-memory store for demo/evaluation purposes
# result_id -> {"ts": float, "result": dict}
LAST_RESULTS: Dict[str, Dict[str, Any]] = {}
RESULT_TTL_SECONDS = 60 * 60  # 1 hour


def _cleanup_results() -> None:
    now = time.time()
    to_delete = [k for k, v in LAST_RESULTS.items() if (now - float(v.get("ts", now))) > RESULT_TTL_SECONDS]
    for k in to_delete:
        LAST_RESULTS.pop(k, None)


def _policy_version(policy_dict: Dict[str, Any]) -> str:
    # Lightweight, deterministic hash for audit
    # (not cryptographic-grade, but good enough for this task)
    import json
    import hashlib

    normalized = json.dumps(policy_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "policy_sha256:" + hashlib.sha256(normalized).hexdigest()


@app.on_event("startup")
def _startup():
    global MODELS
    df = load_training_data("data/sample_offers.csv")
    MODELS = fit_models(df)


@app.get("/", response_class=HTMLResponse)
def ui():
    index_path = STATIC_DIR / "index.html"
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    _cleanup_results()
    return {
        "status": "ok",
        "models_loaded": MODELS is not None,
        "version": APP_VERSION,
        "cached_results": len(LAST_RESULTS),
    }


@app.post("/decide", response_model=DecideResponse)
def decide(req: DecideRequest):
    _cleanup_results()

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

    rid = uuid4().hex
    resp = DecideResponse(
        result_id=rid,
        model_version=APP_VERSION,
        policy_version=_policy_version(req.policy.model_dump()),
        decision=overall["decision"],
        chosen_offer_id=overall.get("chosen_offer_id", None),
        reasons=overall["reasons"],
        evidence=overall["evidence"],
        confidence=overall["confidence"],
        recommended_next_action=overall["recommended_next_action"],
        offer_results=offer_results,
    )

    LAST_RESULTS[rid] = {"ts": time.time(), "result": resp.model_dump()}
    return JSONResponse(content=resp.model_dump())


@app.post("/decide_from_files")
async def decide_from_files(files: List[UploadFile] = File(...)):
    _cleanup_results()

    # Rewind streams (UploadFile can be read once unless seek(0))
    for f in files:
        try:
            await f.seek(0)
        except Exception:
            pass

    parsed = await convert_files_to_request_json(files)
    policy_dict = parsed.get("policy")
    offers_list = parsed.get("offers") or []
    source_evidence = parsed.get("source_evidence") or {}

    if not offers_list:
        return JSONResponse(
            status_code=422,
            content={
                "error": "No offers found in uploaded files (JSON/CSV/PDF/DOCX/TXT).",
                "source_evidence": source_evidence,
                "recommended_next_action": "Upload request.json (policy+offers) OR upload policy.json + offers.json, or upload a CSV with offer fields, or a PDF/DOCX/TXT with clear 'Offer ID:' blocks.",
            },
        )

    if policy_dict is None:
        return JSONResponse(
            status_code=422,
            content={
                "error": "Offers were found, but policy is missing.",
                "offers_detected": offers_list,
                "source_evidence": source_evidence,
                "recommended_next_action": "Upload policy.json (or request.json containing policy+offers).",
            },
        )

    req = DecideRequest(policy=policy_dict, offers=offers_list)
    resp = decide(req)

    # Inject source evidence at the top-level evidence for auditability
    try:
        payload = resp.body
        # resp.body is bytes for JSONResponse
        import json

        obj = json.loads(payload.decode("utf-8"))
        obj.setdefault("evidence", {})
        obj["evidence"]["source_evidence"] = source_evidence
        # update cache too
        rid = obj.get("result_id")
        if rid:
            LAST_RESULTS[rid] = {"ts": time.time(), "result": obj}
        return JSONResponse(content=obj)
    except Exception:
        return resp


def _format_offer_lines(offers: List[Dict[str, Any]]) -> str:
    lines = []
    for o in offers:
        oid = o.get("offer_id")
        reasons = o.get("reasons") or []
        lines.append(f"{oid}: " + "; ".join(reasons))
    return "\n".join(lines)


def _extract_key_evidence(o: Dict[str, Any]) -> Dict[str, Any]:
    ev = (o.get("evidence") or {}).copy()
    keep = [
        "decision_path",
        "missing_fields",
        "validation_errors",
        "anomaly_score",
        "p_good",
        "confidence_proxy",
        "thresholds",
        "price",
        "lead_time",
        "supplier_rating",
        "defect_rate",
        "ESG_score",
        "past_delivery_delay",
        "max_budget",
        "max_lead_time",
        "min_supplier_rating",
        "max_defect_rate",
        "min_esg_score",
        "max_past_delivery_delay",
    ]
    return {k: ev.get(k) for k in keep if k in ev}


@app.post("/chat_about_result")
async def chat_about_result(payload: dict):
    _cleanup_results()

    q = (payload.get("question") or "").strip()
    ql = q.lower().strip()

    # Prefer result_id lookup
    rid = payload.get("result_id")
    if rid and rid in LAST_RESULTS:
        result = LAST_RESULTS[rid]["result"]
    else:
        # Backward-compatible: allow posting the whole result
        result = payload.get("result") or {}

    offer_results = result.get("offer_results", [])

    if not offer_results and result.get("decision") is None:
        return {"answer": "No decision results available. Upload policy+offers and run decision first."}

    # Intent: overall summary
    if any(k in ql for k in ["summary", "overall", "what happened", "result"]):
        return {
            "answer": (
                f"Overall decision: {result.get('decision')}\n"
                f"Chosen offer: {result.get('chosen_offer_id')}\n"
                f"Reasons: " + "; ".join(result.get("reasons", []))
            )
        }

    # Intent: why PASS/FAIL/NEEDS_INFO
    if "why" in ql and "pass" in ql:
        passes = [o for o in offer_results if o.get("decision") == "PASS"]
        if not passes:
            return {"answer": "No offers were PASS in the last run."}
        lines = []
        for o in passes:
            lines.append(f"{o.get('offer_id')}: " + "; ".join(o.get("reasons", [])))
        return {"answer": "PASS reasons:\n" + "\n".join(lines)}

    if ("why" in ql and "fail" in ql) or ("fail" in ql and "reason" in ql):
        fails = [o for o in offer_results if o.get("decision") == "FAIL"]
        if not fails:
            return {"answer": "No offers failed in the last run."}
        return {"answer": "FAIL reasons:\n" + _format_offer_lines(fails)}

    if ("why" in ql and "needs" in ql) or ("needs info" in ql) or ("need info" in ql) or ("missing" in ql):
        needs = [o for o in offer_results if o.get("decision") == "NEEDS_INFO"]
        if not needs:
            return {"answer": "No offers were NEEDS_INFO in the last run."}
        return {"answer": "NEEDS_INFO reasons:\n" + _format_offer_lines(needs)}

    # Intent: OOD/anomaly
    if any(k in ql for k in ["ood", "anomaly", "out of distribution", "out-of-distribution"]):
        lines = []
        for o in offer_results:
            ev = o.get("evidence") or {}
            a = ev.get("anomaly_score", None)
            dp = ev.get("decision_path", None)
            if a is not None or dp is not None:
                lines.append(f"{o.get('offer_id')}: anomaly_score={a}, decision_path={dp}")
        if not lines:
            return {"answer": "No anomaly/OOD evidence fields were found in the last result."}
        return {"answer": "OOD/anomaly signals:\n" + "\n".join(lines)}

    # Intent: thresholds/confidence
    if any(k in ql for k in ["threshold", "confidence", "p_good", "pgood", "probability"]):
        lines = []
        for o in offer_results:
            ev = o.get("evidence") or {}
            lines.append(
                f"{o.get('offer_id')}: p_good={ev.get('p_good')}, "
                f"confidence_proxy={ev.get('confidence_proxy')}, "
                f"thresholds={ev.get('thresholds')}"
            )
        return {"answer": "Model signals:\n" + "\n".join(lines)}

    # Intent: best/chosen
    if any(k in ql for k in ["best", "chosen", "recommend"]):
        chosen = result.get("chosen_offer_id")
        if chosen:
            return {
                "answer": (
                    f"Recommended offer: {chosen}\n"
                    f"Overall reason: " + "; ".join(result.get("reasons", []))
                )
            }
        return {"answer": f"No chosen offer. Overall decision: {result.get('decision')}"}

    # Intent: evidence used (compact)
    if any(k in ql for k in ["evidence", "fields used", "what did you use"]):
        out = []
        for o in offer_results:
            out.append(f"{o.get('offer_id')}: {_extract_key_evidence(o)}")
        return {"answer": "Key evidence per offer:\n" + "\n".join(out)}

    return {
        "answer": (
            "Try asking:\n"
            "- 'overall summary'\n"
            "- 'why FAIL?'\n"
            "- 'why NEEDS_INFO / what is missing?'\n"
            "- 'was it OOD/anomalous?'\n"
            "- 'show thresholds and confidence'\n"
            "- 'what evidence/fields were used?'"
        )
    }
