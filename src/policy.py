from dataclasses import dataclass


@dataclass(frozen=True)
class FieldSpec:
    name: str
    required: bool
    hard_missing: bool  # if missing and required, is it immediate FAIL?


def required_fields_from_policy(policy):
    specs = []
    specs.append(FieldSpec("price", True, False))
    specs.append(FieldSpec("lead_time", True, False))
    specs.append(FieldSpec("supplier_rating", policy.require_supplier_rating, False))
    specs.append(FieldSpec("defect_rate", policy.require_defect_rate, False))
    specs.append(FieldSpec("ESG_score", policy.require_esg_score, False))
    specs.append(FieldSpec("past_delivery_delay", False, False))
    return specs
