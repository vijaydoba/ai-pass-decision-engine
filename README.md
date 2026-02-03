# AI-Pass – Procurement Decision Engine (Rules + ML + OOD)

This repo implements a minimal but serious decision system for supplier offers.
It outputs PASS / FAIL / NEEDS_INFO plus explanations and a machine-readable JSON for audit/automation.

Live API

- Local Docs: http://localhost:8000/docs
- Live Docs: https://ai-pass-decision-engine.onrender.com/docs
- Live Health: https://ai-pass-decision-engine.onrender.com/health

## Part 1 — Problem definition

**Inputs**

- Offers: price, lead_time, supplier_rating, defect_rate, ESG_score, past_delivery_delay
- Policy: hard constraints + thresholds

**Outputs**

- Decision: PASS / FAIL / NEEDS_INFO
- Reasons + evidence + confidence + recommended_next_action

**High-risk**

- False PASS is unacceptable (approving a risky supplier/offer).

**Deterministic vs probabilistic**

- Deterministic: schema checks, missing required fields, hard constraint enforcement.
- Probabilistic: ML p_good score + uncertainty proxy.
- Uncertainty handling: abstention to NEEDS_INFO when OOD or borderline.

## Part 2 — Data & features

Training data is a small CSV under `data/sample_offers.csv`.
Preprocessing:

- Median imputation + scaling via sklearn pipeline.

Hard constraints:

- budget, lead time, min rating, max defect rate, min ESG, max past delay.

Soft signals:

- ML uses all numeric fields to estimate p_good.

Missing handling:

- Missing required fields -> NEEDS_INFO.
- Invalid ranges -> FAIL.

Decision triggers (explicit)

- Immediate FAIL:
  - Any hard constraint violation (price > max_budget, lead_time > max_lead_time, supplier_rating < min_supplier_rating, defect_rate > max_defect_rate, ESG_score < min_esg_score, past_delivery_delay > max_past_delivery_delay).
  - Invalid / impossible values (e.g., negative price, defect_rate outside [0, 1]).
  - Extreme anomaly/OOD signal (anomaly_score >= anomaly_fail_threshold) indicating an abnormal or potentially unsafe offer.
- NEEDS_INFO:
  - Missing required fields (e.g., defect_rate when require_defect_rate=true, supplier_rating when require_supplier_rating=true).
  - Offer is out-of-distribution but not clearly violating rules (anomaly_score >= anomaly_needs_info_threshold), so the system abstains to reduce false PASS.

## Part 3 — Decision engine

Pipeline:

1. Rules layer:
   - Validate ranges and enforce policy constraints -> FAIL or NEEDS_INFO.
2. ML layer:
   - LogisticRegression predicts p_good.
   - Confidence proxy derived from distance to 0.5.
3. OOD gate:
   - IsolationForest anomaly score -> NEEDS_INFO / FAIL (extreme).
4. Final decision:
   - PASS only if rules pass + not OOD + p_good above threshold.

LLM is not used for decisions.

## Part 4 — Robustness & OOD

OOD/anomaly is detected using IsolationForest trained on the preprocessed feature space.

- High anomaly -> NEEDS_INFO (abstain).
- Extreme anomaly -> FAIL.
  Decision path is recorded in `evidence.decision_path` for auditing.

## Part 5 — Evaluation strategy (plan)

Metrics:

- False PASS rate (critical)
- Precision/recall for FAIL
- Coverage: % PASS/FAIL vs NEEDS_INFO
- Calibration/Brier score (if expanded)

Baselines:

- Rules-only
- ML-only

Ablations:

- Remove OOD gate
- Remove conservative mode
- Sweep thresholds and plot tradeoff (coverage vs false PASS)

## Part 6 — Output format

Human-readable:

- decision + reasons bullets + evidence

Machine-readable JSON:

- decision, reasons, evidence, confidence, recommended_next_action
  This supports automation, auditing (decision_path), and monitoring.

## Part 7 — Deployment thinking

Expose as REST API:

- GET /health
- POST /decide

Inference latency:

- Small sklearn models + simple rules => low latency per request.

Monitoring/logging signals:

- decision_path, anomaly_score, p_good, confidence_proxy, missing_fields, policy version, request_id.

Render deployment (reproducible):

- Build: pip install -r requirements.txt
- Start: uvicorn src.api:app --host 0.0.0.0 --port $PORT

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

## Improvements with more time

- Add probability calibration (e.g., Platt scaling / isotonic regression) and validate confidence quality on a held-out set.
- Make OOD/anomaly thresholds stable by setting them from training-data quantiles (instead of per-request normalization) and document expected false-positive rate.
- Implement an evaluation script that reports false PASS rate, FAIL precision/recall, and coverage (% PASS/FAIL vs NEEDS_INFO), plus ablations (rules-only, ML-only, no-OOD).
- Add unit tests for rule logic, missing-field handling, and regression tests for PASS/FAIL/NEEDS_INFO behavior.
- Persist trained artifacts (model + preprocessors + thresholds) with versioning and include structured logging for monitoring (p_good, anomaly_score, decision_path, missing_fields, policy version).
