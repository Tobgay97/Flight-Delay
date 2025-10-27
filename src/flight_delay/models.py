from dataclasses import dataclass
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier

@dataclass
class ModelConfig:
    n_estimators: int = 200
    random_state: int = 42

def make_default_classifier(cfg: ModelConfig) -> BaseEstimator:
    return RandomForestClassifier(n_estimators=cfg.n_estimators, random_state=cfg.random_state, n_jobs=-1)
