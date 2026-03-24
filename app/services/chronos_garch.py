from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

try:
    from arch import arch_model
except Exception:  # pragma: no cover
    arch_model = None

try:
    from chronos import ChronosPipeline
except Exception:  # pragma: no cover
    ChronosPipeline = None

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


@dataclass
class ForecastResult:
    mean: List[float]
    lower_90: List[float]
    upper_90: List[float]
    volatility: List[float]


class ChronosGARCH:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.pipeline = None
        self.garch_fit = None
        self.series: np.ndarray | None = None
        self.chronos_loaded = False
        self._chronos_runtime_failed = False
        self._garch_residual_scale = 1.0

    def load_chronos(self) -> None:
        if not self.settings.enable_chronos:
            logger.info("Chronos disabled by configuration. Using fallback forecasts.")
            self.pipeline = None
            self.chronos_loaded = False
            return

        if ChronosPipeline is None:
            logger.warning("Chronos library not available; using statistical fallback forecasts.")
            self.pipeline = None
            self.chronos_loaded = False
            return

        try:
            self.pipeline = ChronosPipeline.from_pretrained(
                self.settings.chronos_model_name,
                device_map="auto",
            )
            self.chronos_loaded = True
            logger.info("Chronos model loaded: %s", self.settings.chronos_model_name)
        except Exception as exc:
            logger.warning("Chronos model load failed, using fallback: %s", exc)
            self.pipeline = None
            self.chronos_loaded = False

    @staticmethod
    def prepare_daily_series(incidents_df: pd.DataFrame) -> pd.Series:
        data = incidents_df.copy()
        data["date"] = pd.to_datetime(data["date"]).dt.date
        grouped = data.groupby("date")["incident_count"].sum().sort_index()
        daily_index = pd.date_range(start=min(grouped.index), end=max(grouped.index), freq="D")
        series = grouped.reindex(daily_index.date, fill_value=0.0)
        return series.astype(float)

    def fit_garch(self, daily_series: pd.Series) -> None:
        self.series = daily_series.values.astype(float)
        if len(self.series) < 20:
            logger.warning("Not enough data points to fit GARCH.")
            self.garch_fit = None
            return

        insample_preds = self._rolling_in_sample_predictions(self.series)
        residuals = self.series[1:] - insample_preds
        residuals = residuals[np.isfinite(residuals)]
        if len(residuals) < 10:
            self.garch_fit = None
            return

        if arch_model is None:
            logger.warning("arch package not available; skipping GARCH fit.")
            self.garch_fit = None
            return

        # Scale residuals into a numerically stable range for ARCH optimizer.
        residual_std = float(np.std(residuals))
        if residual_std <= 1e-8:
            self._garch_residual_scale = 1.0
        else:
            target_std = 10.0
            self._garch_residual_scale = target_std / residual_std
        scaled = residuals * self._garch_residual_scale
        try:
            model = arch_model(
                scaled,
                vol="Garch",
                p=self.settings.garch_p,
                q=self.settings.garch_q,
                dist="normal",
                rescale=False,
            )
            self.garch_fit = model.fit(disp="off")
        except Exception as exc:
            logger.warning("GARCH fit failed: %s", exc)
            self.garch_fit = None

    def _rolling_in_sample_predictions(self, series: np.ndarray) -> np.ndarray:
        preds = []
        for i in range(1, len(series)):
            context = series[:i]
            preds.append(self._forecast_next_value(context))
        return np.array(preds, dtype=float)

    def _forecast_next_value(self, context: np.ndarray) -> float:
        if context.size == 0:
            return 0.0
        if self.pipeline is None or torch is None:
            window = context[-14:] if len(context) >= 14 else context
            return float(np.mean(window))

        # Chronos can generate probabilistic forecasts; median is used as point estimate.
        try:
            tensor_context = torch.tensor(context, dtype=torch.float32)
            forecast = self.pipeline.predict([tensor_context], prediction_length=1, num_samples=64)
            arr = forecast.detach().cpu().numpy()
            if arr.ndim == 3:
                return float(np.median(arr[0, :, 0]))
            if arr.ndim == 2:
                return float(np.median(arr[:, 0]))
            return float(np.median(arr))
        except Exception as exc:
            if not self._chronos_runtime_failed:
                logger.warning("Chronos prediction failed, switching to fallback: %s", exc)
                self._chronos_runtime_failed = True
            self.pipeline = None
            self.chronos_loaded = False
            return float(np.mean(context[-14:]))

    def forecast(self, horizon: int) -> ForecastResult:
        if self.series is None or len(self.series) == 0:
            mean = [0.0] * horizon
            vol = [1.0] * horizon
            return ForecastResult(mean=mean, lower_90=mean, upper_90=mean, volatility=vol)

        mean_forecast = self._chronos_mean_forecast(horizon)
        vol_forecast = self._garch_volatility_forecast(horizon)
        z_90 = 1.645
        lower = [max(0.0, m - (z_90 * v)) for m, v in zip(mean_forecast, vol_forecast)]
        upper = [max(0.0, m + (z_90 * v)) for m, v in zip(mean_forecast, vol_forecast)]
        return ForecastResult(mean=mean_forecast, lower_90=lower, upper_90=upper, volatility=vol_forecast)

    def _chronos_mean_forecast(self, horizon: int) -> List[float]:
        context = self.series.astype(float)
        if self.pipeline is None or torch is None:
            baseline = float(np.mean(context[-14:]))
            slope = float(np.mean(np.diff(context[-14:]))) if len(context) > 14 else 0.0
            return [max(0.0, baseline + (i * slope * 0.1)) for i in range(1, horizon + 1)]

        try:
            tensor_context = torch.tensor(context, dtype=torch.float32)
            forecast = self.pipeline.predict([tensor_context], prediction_length=horizon, num_samples=256)
            arr = forecast.detach().cpu().numpy()
            if arr.ndim == 3:
                med = np.median(arr[0], axis=0)
            elif arr.ndim == 2:
                med = np.median(arr, axis=0)
            else:
                med = arr
            med = np.maximum(med, 0.0)
            return med.tolist()
        except Exception as exc:
            if not self._chronos_runtime_failed:
                logger.warning("Chronos horizon forecast failed, switching to fallback: %s", exc)
                self._chronos_runtime_failed = True
            self.pipeline = None
            self.chronos_loaded = False
            baseline = float(np.mean(context[-14:]))
            return [max(0.0, baseline) for _ in range(horizon)]

    def _garch_volatility_forecast(self, horizon: int) -> List[float]:
        if self.garch_fit is None:
            if self.series is None or len(self.series) < 2:
                return [1.0] * horizon
            fallback_std = float(np.std(self.series[-30:])) if len(self.series) >= 30 else float(np.std(self.series))
            return [max(0.1, fallback_std)] * horizon

        try:
            garch_forecast = self.garch_fit.forecast(horizon=horizon)
            var = garch_forecast.variance.values[-1] / (self._garch_residual_scale**2)
            vol = np.sqrt(np.maximum(var, 1e-6))
            return vol.tolist()
        except Exception as exc:
            logger.warning("GARCH forecast failed, using fallback volatility: %s", exc)
            return [1.0] * horizon

    def realized_volatility(self, window: int = 30) -> float:
        if self.series is None or len(self.series) < 2:
            return 0.0
        w = min(window, len(self.series))
        return float(np.std(self.series[-w:]))

    def monte_carlo(self, horizon: int, n_sim: int = 10000) -> Dict[str, float | int | Dict[str, float]]:
        forecast = self.forecast(horizon)
        mean = np.asarray(forecast.mean, dtype=float)
        vol = np.asarray(forecast.volatility, dtype=float)

        rng = np.random.default_rng(seed=42)
        shocks = rng.normal(loc=0.0, scale=1.0, size=(n_sim, horizon))
        paths = np.maximum(0.0, mean + (shocks * vol))
        totals = paths.sum(axis=1)

        var_90 = float(np.percentile(totals, 10))
        var_95 = float(np.percentile(totals, 5))
        var_99 = float(np.percentile(totals, 1))

        tail_95 = totals[totals <= var_95]
        expected_shortfall_95 = float(np.mean(tail_95)) if len(tail_95) > 0 else var_95

        hist_avg = float(np.mean(self.series[-30:])) if self.series is not None and len(self.series) > 0 else 1.0
        extreme_threshold = 2.0 * hist_avg * horizon
        extreme_probability = float(np.mean(totals > extreme_threshold))

        percentiles = {
            "5": float(np.percentile(totals, 5)),
            "25": float(np.percentile(totals, 25)),
            "50": float(np.percentile(totals, 50)),
            "75": float(np.percentile(totals, 75)),
            "95": float(np.percentile(totals, 95)),
        }

        return {
            "scenarios": int(n_sim),
            "var_90": round(var_90, 4),
            "var_95": round(var_95, 4),
            "var_99": round(var_99, 4),
            "expected_shortfall_95": round(expected_shortfall_95, 4),
            "extreme_probability": round(extreme_probability, 6),
            "percentiles": {k: round(v, 4) for k, v in percentiles.items()},
        }
