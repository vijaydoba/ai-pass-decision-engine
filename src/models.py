from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline

FEATURES: List[str] = [
    "price",
    "lead_time",
    "supplier_rating",
    "defect_rate",
    "ESG_score",
    "past_delivery_delay",
]


@dataclass
class FittedModels:
    clf: Pipeline
    ood: BaseEstimator
    feature_names: List[str] = None
    version: str = "v1"


def offer_to_vector(offer, feature_names: Optional[List[str]] = None):
    fns = feature_names or FEATURES
    row = []
    for f in fns:
        row.append(getattr(offer, f, None))
    return row


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))
