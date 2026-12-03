"""Loading the model once, and scoring with it."""
import json
import logging
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import pandas as pd

from shared.schemas import FEATURE_ORDER, ChurnInput, ModelInfo

log = logging.getLogger("churn_api")


class ChurnModel:
    def __init__(self, model_path: str, meta_path: str, threshold: float | None = None):
        self.pipeline = joblib.load(Path(model_path))
        meta = json.loads(Path(meta_path).read_text())
        self.info = ModelInfo(**meta)
        self.threshold = threshold if threshold is not None else self.info.threshold
        self._check_versions()

    def _check_versions(self):
        """Warn loudly if the server's libraries differ from the ones used in training."""
        for lib, trained in self.info.library_versions.items():
            try:
                installed = version(lib)
            except PackageNotFoundError:
                installed = "missing"
            if installed != trained:
                log.warning("%s: trained with %s, server has %s. Pin it in requirements.", lib, trained, installed)

    @property
    def version(self) -> str:
        return self.info.version

    def predict_proba(self, customers: list[ChurnInput]) -> list[float]:
        X = pd.DataFrame([c.to_model_row() for c in customers], columns=FEATURE_ORDER)
        return self.pipeline.predict_proba(X)[:, 1].tolist()
