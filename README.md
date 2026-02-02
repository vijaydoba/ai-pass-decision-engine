# AI-Pass – Procurement Decision Engine (Rules + ML + OOD)

This repo implements a minimal but serious decision system for supplier offers.
It outputs PASS / FAIL / NEEDS_INFO plus explanations and a machine-readable JSON for audit/automation.

Live API:

- Local: http://localhost:8000/docs
- Render:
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

- POST /decide
  Latency:
- small sklearn models -> fast inference
  Monitoring/logging:
- decision_path, anomaly_score, p_good, missing_fields, policy version, request_id

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```
