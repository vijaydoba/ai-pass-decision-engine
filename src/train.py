import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .models import FEATURES, FittedModels


def load_training_data(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def build_clf_pipeline() -> Pipeline:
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
    return Pipeline(steps=[("pre", pre), ("clf", clf)])


def fit_models(df: pd.DataFrame) -> FittedModels:
    X = df[FEATURES].copy()
    y = df["label_good_outcome"].astype(int).values

    clf = build_clf_pipeline()
    clf.fit(X, y)

    # OOD model trained in the same transformed space
    X_trans = clf.named_steps["pre"].transform(X)
    ood = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
    )
    ood.fit(X_trans)

    return FittedModels(clf=clf, ood=ood, feature_names=FEATURES, version="v1")


def predict_p_good(models: FittedModels, X_df: pd.DataFrame) -> np.ndarray:
    return models.clf.predict_proba(X_df)[:, 1]


def anomaly_score_0_1(models: FittedModels, X_df: pd.DataFrame) -> np.ndarray:
    X_trans = models.clf.named_steps["pre"].transform(X_df)
    s = models.ood.score_samples(X_trans)  # higher = more normal
    s_min = float(np.min(s))
    s_max = float(np.max(s))
    if abs(s_max - s_min) < 1e-9:
        return np.zeros_like(s)
    normal_0_1 = (s - s_min) / (s_max - s_min)
    return 1.0 - normal_0_1
