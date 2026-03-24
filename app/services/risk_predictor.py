import pickle
from pathlib import Path
from typing import Dict

import pandas as pd

from app.config import get_settings
from app.utils.helpers import clamp
from app.utils.logger import get_logger

logger = get_logger(__name__)


class RiskPredictor:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.model = None
        self.model_loaded = False

    def load_model(self) -> None:
        model_path = Path(self.settings.model_path)
        if not model_path.exists():
            logger.warning("Risk model file not found at %s. Using fallback scoring.", model_path)
            self.model = None
            self.model_loaded = False
            return

        with open(model_path, "rb") as file:
            self.model = pickle.load(file)
        self.model_loaded = True
        logger.info("Risk model loaded from %s", model_path)

    def predict_risk(self, features: Dict[str, float | str]) -> float:
        if self.model is None:
            return self._fallback_score(features)

        input_df = pd.DataFrame([features])
        value = float(self.model.predict(input_df)[0])
        return clamp(value, 0.0, 1.0)

    def _fallback_score(self, features: Dict[str, float | str]) -> float:
        weighted = (
            0.25 * float(features.get("weather_risk_index", 0.25))
            + 0.25 * float(features.get("route_risk_index", 0.4))
            + 0.25 * float(features.get("geopolitical_risk_score", 0.3))
            + 0.25 * float(features.get("historical_risk_index", 0.3))
        )
        hazardous = 0.12 if float(features.get("hazardous_materials", 0.0)) > 0 else 0.0
        temp_ctrl_benefit = -0.03 if float(features.get("temperature_controlled", 0.0)) > 0 else 0.0
        return clamp(weighted + hazardous + temp_ctrl_benefit, 0.0, 1.0)
