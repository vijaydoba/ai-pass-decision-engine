from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

Decision = Literal["PASS", "FAIL", "NEEDS_INFO"]


class Offer(BaseModel):
    offer_id: str = Field(..., description="Unique offer identifier")
    price: Optional[float] = None
    lead_time: Optional[float] = None
    supplier_rating: Optional[float] = None
    defect_rate: Optional[float] = Field(None, description="Fraction, e.g., 0.01 = 1%")
    ESG_score: Optional[float] = None
    past_delivery_delay: Optional[float] = None


class Policy(BaseModel):
    currency: str = "EUR"

    # Hard constraints
    max_budget: float = 10000.0
    max_lead_time: float = 21.0
    min_supplier_rating: float = 3.5
    max_defect_rate: float = 0.02
    min_esg_score: float = 60.0
    max_past_delivery_delay: float = 7.0

    # Required fields
    require_defect_rate: bool = True
    require_esg_score: bool = False
    require_supplier_rating: bool = True

    # Thresholds
    pass_threshold: float = 0.75
    fail_threshold: float = 0.25

    # OOD/anomaly behavior (0..1 where higher = more anomalous)
    anomaly_needs_info_threshold: float = 0.60
    anomaly_fail_threshold: float = 0.80

    conservative_mode: bool = True


class DecideRequest(BaseModel):
    policy: Policy
    offers: List[Offer]

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "policy": {
                        "currency": "EUR",
                        "max_budget": 10000,
                        "max_lead_time": 21,
                        "min_supplier_rating": 3.5,
                        "max_defect_rate": 0.02,
                        "min_esg_score": 60,
                        "max_past_delivery_delay": 7,
                        "require_defect_rate": True,
                        "require_esg_score": False,
                        "require_supplier_rating": True,
                        "pass_threshold": 0.75,
                        "fail_threshold": 0.25,
                        "anomaly_needs_info_threshold": 0.60,
                        "anomaly_fail_threshold": 0.80,
                        "conservative_mode": True,
                    },
                    "offers": [
                        {
                            "offer_id": "offer_A",
                            "price": 9500,
                            "lead_time": 10,
                            "supplier_rating": 4.6,
                            "defect_rate": 0.008,
                            "ESG_score": 78,
                            "past_delivery_delay": 2,
                        },
                        {
                            "offer_id": "offer_B",
                            "price": 12000,
                            "lead_time": 25,
                            "supplier_rating": 4.2,
                            "defect_rate": 0.015,
                            "ESG_score": 65,
                            "past_delivery_delay": 6,
                        },
                        {
                            "offer_id": "offer_C_missing_defect",
                            "price": 9800,
                            "lead_time": 12,
                            "supplier_rating": 4.1,
                            "defect_rate": None,
                            "ESG_score": 70,
                            "past_delivery_delay": 3,
                        },
                    ],
                }
            ]
        }
    }


class OfferDecision(BaseModel):
    offer_id: str
    decision: Decision
    confidence: float
    reasons: List[str]
    evidence: Dict[str, Any]
    recommended_next_action: str


class DecideResponse(BaseModel):
    # New audit/chat fields
    result_id: str
    model_version: str
    policy_version: str

    # Mandatory output fields
    decision: Decision
    chosen_offer_id: Optional[str] = None
    reasons: List[str]
    evidence: Dict[str, Any]
    confidence: float
    recommended_next_action: str
    offer_results: List[OfferDecision]
