from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .models import FEATURES, FittedModels, offer_to_vector
from .policy import required_fields_from_policy
from .schemas import Offer, Policy


def _missing_fields(offer: Offer, policy: Policy) -> List[str]:
    missing = []
    for spec in required_fields_from_policy(policy):
        if not spec.required:
            continue
        if getattr(offer, spec.name, None) is None:
            missing.append(spec.name)
    return missing


def _range_checks(offer: Offer) -> List[str]:
    issues = []
    if offer.price is not None and offer.price < 0:
        issues.append("price must be >= 0")
    if offer.lead_time is not None and offer.lead_time < 0:
        issues.append("lead_time must be >= 0")
    if offer.supplier_rating is not None and not (0 <= offer.supplier_rating <= 5):
        issues.append("supplier_rating must be between 0 and 5")
    if offer.defect_rate is not None and not (0 <= offer.defect_rate <= 1):
        issues.append("defect_rate must be between 0 and 1 (fraction)")
    if offer.ESG_score is not None and not (0 <= offer.ESG_score <= 100):
        issues.append("ESG_score must be between 0 and 100")
    if offer.past_delivery_delay is not None and offer.past_delivery_delay < 0:
        issues.append("past_delivery_delay must be >= 0")
    return issues


def apply_rules(offer: Offer, policy: Policy) -> Tuple[str, List[str], Dict[str, Any]]:
    reasons: List[str] = []
    evidence: Dict[str, Any] = {}

    # Basic validation
    range_issues = _range_checks(offer)
    if range_issues:
        reasons.extend([f"Invalid input: {x}" for x in range_issues])
        evidence["validation_errors"] = range_issues
        return "FAIL", reasons, evidence

    missing = _missing_fields(offer, policy)
    if missing:
        reasons.append(f"Missing required fields: {', '.join(missing)}")
        evidence["missing_fields"] = missing
        return "NEEDS_INFO", reasons, evidence

    # Hard constraints
    hard_fail = []
    if offer.price is not None and offer.price > policy.max_budget:
        hard_fail.append(f"Price {offer.price} exceeds budget {policy.max_budget}")
        evidence["price"] = offer.price
        evidence["max_budget"] = policy.max_budget

    if offer.lead_time is not None and offer.lead_time > policy.max_lead_time:
        hard_fail.append(f"Lead time {offer.lead_time} exceeds max {policy.max_lead_time}")
        evidence["lead_time"] = offer.lead_time
        evidence["max_lead_time"] = policy.max_lead_time

    if offer.supplier_rating is not None and offer.supplier_rating < policy.min_supplier_rating:
        hard_fail.append(
            f"Supplier rating {offer.supplier_rating} below minimum {policy.min_supplier_rating}"
        )
        evidence["supplier_rating"] = offer.supplier_rating
        evidence["min_supplier_rating"] = policy.min_supplier_rating

    if offer.defect_rate is not None and offer.defect_rate > policy.max_defect_rate:
        hard_fail.append(f"Defect rate {offer.defect_rate} exceeds max {policy.max_defect_rate}")
        evidence["defect_rate"] = offer.defect_rate
        evidence["max_defect_rate"] = policy.max_defect_rate

    if offer.ESG_score is not None and offer.ESG_score < policy.min_esg_score:
        hard_fail.append(f"ESG score {offer.ESG_score} below minimum {policy.min_esg_score}")
        evidence["ESG_score"] = offer.ESG_score
        evidence["min_esg_score"] = policy.min_esg_score

    if offer.past_delivery_delay is not None and offer.past_delivery_delay > policy.max_past_delivery_delay:
        # treat as hard constraint (can be changed to soft)
        hard_fail.append(
            f"Past delivery delay {offer.past_delivery_delay} exceeds max {policy.max_past_delivery_delay}"
        )
        evidence["past_delivery_delay"] = offer.past_delivery_delay
        evidence["max_past_delivery_delay"] = policy.max_past_delivery_delay

    if hard_fail:
        reasons.extend(hard_fail)
        return "FAIL", reasons, evidence

    reasons.append("All hard constraints satisfied")
    return "OK", reasons, evidence


def _confidence_from_probability(p_good: float) -> float:
    # simple, monotonic confidence: far from 0.5 => higher confidence
    return float(min(1.0, abs(p_good - 0.5) * 2.0))


def score_offer(models: FittedModels, offer: Offer) -> Tuple[float, float]:
    row = offer_to_vector(offer, models.feature_names)
    X_df = pd.DataFrame([row], columns=models.feature_names)

    p_good = float(models.clf.predict_proba(X_df)[0, 1])

    # anomaly score in [0,1] (higher => more anomalous)
    X_trans = models.clf.named_steps["pre"].transform(X_df)
    s = float(models.ood.score_samples(X_trans)[0])
    # single point normalization is tricky; use a stable mapping via sigmoid
    anomaly = float(1.0 / (1.0 + np.exp(5.0 * (s - np.median([s])))))  # gives ~0.5
    # Better: compute batch anomaly in API; we do it in decide_offers_batch below
    return p_good, anomaly


def decide_offer(
    models: FittedModels, offer: Offer, policy: Policy, batch_anomaly_score: float
) -> Tuple[str, List[str], Dict[str, Any], float, str]:
    reasons: List[str] = []
    evidence: Dict[str, Any] = {"offer_id": offer.offer_id}

    # 1) Rules first
    rule_status, rule_reasons, rule_evidence = apply_rules(offer, policy)
    reasons.extend(rule_reasons)
    evidence.update(rule_evidence)

    if rule_status == "FAIL":
        evidence["decision_path"] = "RULES_FAIL"
        return "FAIL", reasons, evidence, 0.95, "Reject offer; request alternative supplier/offer."

    if rule_status == "NEEDS_INFO":
        evidence["decision_path"] = "RULES_NEEDS_INFO"
        return "NEEDS_INFO", reasons, evidence, 0.40, "Request missing required fields and resubmit."

    # 2) ML scoring
    row = offer_to_vector(offer, models.feature_names)
    X_df = pd.DataFrame([row], columns=models.feature_names)
    p_good = float(models.clf.predict_proba(X_df)[0, 1])
    conf = _confidence_from_probability(p_good)

    evidence.update(
        {
            "p_good": round(p_good, 4),
            "confidence_proxy": round(conf, 4),
            "anomaly_score": round(float(batch_anomaly_score), 4),
            "thresholds": {
                "pass_threshold": policy.pass_threshold,
                "fail_threshold": policy.fail_threshold,
                "anomaly_needs_info_threshold": policy.anomaly_needs_info_threshold,
                "anomaly_fail_threshold": policy.anomaly_fail_threshold,
            },
        }
    )

    # 3) OOD/anomaly gate
    if batch_anomaly_score >= policy.anomaly_fail_threshold:
        reasons.append(f"Extreme anomaly score ({batch_anomaly_score:.2f}) => likely abnormal/unsupported offer")
        evidence["decision_path"] = "OOD_FAIL"
        return "FAIL", reasons, evidence, 0.90, "Reject offer; investigate abnormal inputs or request clarification."

    if batch_anomaly_score >= policy.anomaly_needs_info_threshold:
        reasons.append(f"OOD/anomalous offer detected (anomaly {batch_anomaly_score:.2f}) => abstain")
        evidence["decision_path"] = "OOD_NEEDS_INFO"
        return "NEEDS_INFO", reasons, evidence, 0.60, "Request supporting docs / verify fields; then re-evaluate."

    # 4) Probabilistic decision thresholds
    if p_good >= policy.pass_threshold and conf >= 0.5:
        reasons.append(f"High predicted success probability (p_good={p_good:.2f}) with sufficient confidence")
        evidence["decision_path"] = "ML_PASS"
        return "PASS", reasons, evidence, float(min(0.99, 0.6 + 0.4 * conf)), "Proceed to approval / create PO."

    if policy.conservative_mode and p_good <= policy.fail_threshold:
        reasons.append(f"Low predicted success probability (p_good={p_good:.2f}) in conservative mode")
        evidence["decision_path"] = "ML_FAIL"
        return "FAIL", reasons, evidence, float(min(0.99, 0.6 + 0.4 * conf)), "Reject offer; request better terms."

    reasons.append("Borderline/uncertain => NEEDS_INFO to minimize false PASS")
    evidence["decision_path"] = "ML_NEEDS_INFO"
    return "NEEDS_INFO", reasons, evidence, float(min(0.85, 0.5 + 0.35 * conf)), "Request additional evidence and re-run evaluation."


def decide_offers_batch(models: FittedModels, offers: List[Offer], policy: Policy):
    # Build batch DF for better anomaly normalization
    X = pd.DataFrame(
        [offer_to_vector(o, models.feature_names) for o in offers],
        columns=models.feature_names,
    )
    X_trans = models.clf.named_steps["pre"].transform(X)
    s = models.ood.score_samples(X_trans)  # higher = more normal
    s_min, s_max = float(np.min(s)), float(np.max(s))
    if abs(s_max - s_min) < 1e-9:
        anomaly_scores = np.zeros_like(s)
    else:
        normal_0_1 = (s - s_min) / (s_max - s_min)
        anomaly_scores = 1.0 - normal_0_1  # higher => more anomalous

    per_offer = []
    for offer, a in zip(offers, anomaly_scores):
        d, rs, ev, cf, nxt = decide_offer(models, offer, policy, float(a))
        per_offer.append(
            {
                "offer_id": offer.offer_id,
                "decision": d,
                "confidence": float(round(cf, 4)),
                "reasons": rs,
                "evidence": ev,
                "recommended_next_action": nxt,
                "p_good": ev.get("p_good", None),
            }
        )

    # Overall decision: pick best PASS by p_good; else NEEDS_INFO if any; else FAIL
    pass_offers = [x for x in per_offer if x["decision"] == "PASS"]
    if pass_offers:
        best = sorted(pass_offers, key=lambda x: (x["p_good"] or 0), reverse=True)[0]
        overall = {
            "decision": "PASS",
            "chosen_offer_id": best["offer_id"],
            "reasons": ["At least one offer satisfies hard constraints and passes confidence/OOD gates."],
            "evidence": {"chosen_offer_id": best["offer_id"]},
            "confidence": best["confidence"],
            "recommended_next_action": "Proceed with chosen offer; log decision for audit.",
        }
    else:
        needs = [x for x in per_offer if x["decision"] == "NEEDS_INFO"]
        if needs:
            overall = {
                "decision": "NEEDS_INFO",
                "chosen_offer_id": None,
                "reasons": ["No offer is safe to PASS; at least one needs clarification or is borderline/OOD."],
                "evidence": {"needs_info_offer_ids": [x["offer_id"] for x in needs]},
                "confidence": 0.60,
                "recommended_next_action": "Request missing info / verification documents; re-run evaluation.",
            }
        else:
            overall = {
                "decision": "FAIL",
                "chosen_offer_id": None,
                "reasons": ["All offers violate hard constraints or are predicted high-risk in conservative mode."],
                "evidence": {},
                "confidence": 0.85,
                "recommended_next_action": "Reject all; request new offers or relax policy if justified.",
            }

    return overall, per_offer
