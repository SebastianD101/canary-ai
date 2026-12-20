"""SHAP explanations: which features pushed a company's score up or down."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import shap

from canaryai.model.dataset import FEATURES


@dataclass(frozen=True)
class Driver:
    feature: str
    value: float  # the feature's value (NaN = not reported)
    shap: float  # contribution to the log-odds; positive = more risk


@dataclass(frozen=True)
class Score:
    probability: float
    drivers: tuple[Driver, ...]  # largest |shap| first


class RiskModel:
    """A trained booster plus a SHAP explainer, loaded from data/model/."""

    def __init__(self, booster: lgb.Booster) -> None:
        if list(booster.feature_name()) != list(FEATURES):
            raise ValueError("model features do not match canaryai.model.dataset.FEATURES")
        self.booster = booster
        self.explainer = shap.TreeExplainer(booster)

    @classmethod
    def load(cls, path: Path) -> RiskModel:
        return cls(lgb.Booster(model_file=str(path)))

    def shap_values(self, x: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():  # shap notes its binary output format changed
            warnings.simplefilter("ignore", UserWarning)
            values = self.explainer.shap_values(x)
        # Older shap versions return [negative class, positive class] for binary models.
        return np.asarray(values[1] if isinstance(values, list) else values)

    def score(self, x: np.ndarray, top: int = 3) -> list[Score]:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        probs = self.booster.predict(x)
        contrib = self.shap_values(x)
        out = []
        for row, p, s in zip(x, probs, contrib, strict=True):
            order = np.argsort(-np.abs(s), kind="stable")[:top]
            drivers = tuple(Driver(FEATURES[i], float(row[i]), float(s[i])) for i in order)
            out.append(Score(float(p), drivers))
        return out

    def global_importance(self, x: np.ndarray) -> dict[str, float]:
        """Mean |SHAP| per feature, largest first."""
        mean_abs = np.abs(self.shap_values(np.asarray(x, dtype=np.float64))).mean(axis=0)
        order = np.argsort(-mean_abs)
        return {FEATURES[i]: float(mean_abs[i]) for i in order}
