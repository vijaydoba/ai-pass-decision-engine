from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

from .models import FEATURES, FittedModels


def load_training_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df


def build_clf_pipeline():
    numeric_features = FEATURES

    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        ],
        remainder="drop",
    )

    clf = LogisticRegression(max_iter=500, class_weight="balanced")
    pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])
    return pipe


def fit_models(df: pd.DataFrame) -> FittedModels:
    X = df[FEATURES].copy()
    y = df["label_good_outcome"].astype(int).values

    clf = build_clf_pipeline()
    clf.fit(X, y)

    # OOD/anomaly model on same preprocessed feature space (raw -> imputed+scaled)
    X_trans = clf.named_steps["pre"].transform(X)
    ood = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
    )
    ood.fit(X_trans)

    return FittedModels(clf=clf, ood=ood, feature_names=FEATURES, version="v1")


def predict_p_good(models: FittedModels, X_df: pd.DataFrame) -> np.ndarray:
    # returns P(good_outcome=1)
    proba = models.clf.predict_proba(X_df)[:, 1]
    return proba


def anomaly_score_0_1(models: FittedModels, X_df: pd.DataFrame) -> np.ndarray:
    # IsolationForest: higher is more normal; we convert to anomaly score in [0,1]
    X_trans = models.clf.named_steps["pre"].transform(X_df)
    s = models.ood.score_samples(X_trans)  # higher = more normal
    # Normalize robustly using min/max on current batch (fine for this exercise)
    s_min = float(np.min(s))
    s_max = float(np.max(s))
    if abs(s_max - s_min) < 1e-9:
        return np.zeros_like(s)
    normal_0_1 = (s - s_min) / (s_max - s_min)
    anomaly = 1.0 - normal_0_1
    return anomaly
