from __future__ import annotations

import os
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

Chronos2Pipeline = None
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
        self.pipeline_kind = "none"
        self.garch_fit = None
        self.series: np.ndarray | None = None
        self.chronos_loaded = False
        self._chronos_runtime_failed = False
        self._garch_residual_scale = 1.0

    def load_chronos(self) -> None:
        global Chronos2Pipeline, ChronosPipeline

        if not self.settings.enable_chronos:
            logger.info("Chronos disabled by configuration. Using fallback forecasts.")
            self.pipeline = None
            self.chronos_loaded = False
            return

        if self.settings.chronos_local_files_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        if ChronosPipeline is None or Chronos2Pipeline is None:
            try:
                from chronos import Chronos2Pipeline as _Chronos2Pipeline
                from chronos import ChronosPipeline as _ChronosPipeline

                Chronos2Pipeline = _Chronos2Pipeline
                ChronosPipeline = _ChronosPipeline
            except Exception:  # pragma: no cover
                Chronos2Pipeline = None
                ChronosPipeline = None

        use_chronos2 = "chronos-2" in self.settings.chronos_model_name.lower()
        pipeline_cls = Chronos2Pipeline if use_chronos2 else ChronosPipeline

        if pipeline_cls is None:
            logger.warning("Chronos library not available; using statistical fallback forecasts.")
            self.pipeline = None
            self.pipeline_kind = "none"
            self.chronos_loaded = False
            return

        try:
            self.pipeline = pipeline_cls.from_pretrained(
                self.settings.chronos_model_name,
                device_map="auto",
                local_files_only=self.settings.chronos_local_files_only,
            )
            self.pipeline_kind = "chronos2" if use_chronos2 else "chronos"
            self.chronos_loaded = True
            logger.info("Chronos model loaded: %s (%s)", self.settings.chronos_model_name, self.pipeline_kind)
        except Exception as exc:
            logger.warning("Chronos model load failed, using fallback: %s", exc)
            self.pipeline = None
            self.pipeline_kind = "none"
            self.chronos_loaded = False

    @staticmethod
    def prepare_daily_series(incidents_df: pd.DataFrame) -> pd.Series:
        data = incidents_df.copy()
        data["date"] = pd.to_datetime(data["date"]).dt.date
        grouped = data.groupby("date")["incident_count"].sum().sort_index()
        daily_index = pd.date_range(start=min(grouped.index), end=max(grouped.index), freq="D")
        series = grouped.reindex(daily_index.date, fill_value=0.0)
        return series.astype(float)

    def fit_garch(self, daily_series) -> None:
        # Handle both pandas Series and numpy arrays
        if isinstance(daily_series, np.ndarray):
            self.series = daily_series.astype(float)
        else:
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
        # Optimized: Use faster fallback when Chronos is available to avoid per-point inference
        # For GARCH fitting, we only need volatility estimates, not perfect forecasts
        preds = []
        context_window = min(30, len(series))  # Use rolling window instead of expanding
        
        for i in range(1, len(series)):
            context = series[max(0, i - context_window):i]
            preds.append(self._forecast_next_value_fast(context))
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
            self.pipeline_kind = "none"
            self.chronos_loaded = False
            return float(np.mean(context[-14:]))

    def _forecast_next_value_fast(self, context: np.ndarray) -> float:
        """Fast forecast for GARCH fitting - uses exponential weighted moving average instead of Chronos."""
        if context.size == 0:
            return 0.0
        # EMA-based forecast: faster than Chronos, good enough for GARCH residual estimation
        weights = np.exp(-0.1 * np.arange(len(context))[::-1])
        weights = weights / weights.sum()
        return float(np.average(context, weights=weights))

    def forecast(self, horizon: int) -> ForecastResult:
        if self.series is None or len(self.series) == 0:
            mean = [0.0] * horizon
            vol = [0.1] * horizon
            return ForecastResult(mean=mean, lower_90=mean, upper_90=mean, volatility=vol)

        # Lazy fit GARCH on first forecast request if not already fitted
        if self.garch_fit is None and len(self.series) >= 20:
            logger.info("Fitting GARCH on first forecast request (lazy initialization)")
            self.fit_garch(self.series)

        mean_forecast = self._chronos_mean_forecast(horizon)
        vol_forecast = self._garch_volatility_forecast(horizon)
        
        # Ensure arrays are valid
        mean_forecast = [float(np.clip(m, 0, 1e6)) for m in mean_forecast]
        vol_forecast = [float(np.clip(v, 0.01, 100.0)) for v in vol_forecast]
        
        z_90 = 1.645
        lower = [max(0.0, m - (z_90 * v)) for m, v in zip(mean_forecast, vol_forecast)]
        upper = [max(0.0, m + (z_90 * v)) for m, v in zip(mean_forecast, vol_forecast)]
        return ForecastResult(mean=mean_forecast, lower_90=lower, upper_90=upper, volatility=vol_forecast)

    def _chronos_mean_forecast(self, horizon: int) -> List[float]:
        context = self.series.astype(float)
        if self.pipeline is None or torch is None:
            baseline = float(np.mean(context[-14:])) if len(context) >= 14 else float(np.mean(context))
            slope = float(np.mean(np.diff(context[-14:]))) if len(context) > 14 else 0.0
            return [max(0.0, min(baseline + (i * slope * 0.1), 1e6)) for i in range(1, horizon + 1)]

        try:
            if self.pipeline_kind == "chronos2":
                return self._chronos2_mean_forecast(context, horizon)

            tensor_context = torch.tensor(context, dtype=torch.float32)
            forecast = self.pipeline.predict([tensor_context], prediction_length=horizon, num_samples=256)
            arr = forecast.detach().cpu().numpy()
            if arr.ndim == 3:
                med = np.median(arr[0], axis=0)
            elif arr.ndim == 2:
                med = np.median(arr, axis=0)
            else:
                med = arr
            med = np.clip(med, 0.0, 1e6)
            return med.tolist()
        except Exception as exc:
            if not self._chronos_runtime_failed:
                logger.warning("Chronos horizon forecast failed, switching to fallback: %s", exc)
                self._chronos_runtime_failed = True
            self.pipeline = None
            self.pipeline_kind = "none"
            self.chronos_loaded = False
            baseline = float(np.mean(context[-14:])) if len(context) >= 14 else float(np.mean(context))
            return [max(0.0, baseline) for _ in range(horizon)]

    def _chronos2_mean_forecast(self, context: np.ndarray, horizon: int) -> List[float]:
        timestamps = pd.date_range("2000-01-01", periods=len(context), freq="D")
        context_df = pd.DataFrame(
            {
                "item_id": "global_incidents",
                "timestamp": timestamps,
                "target": context.astype(float),
            }
        )
        prediction_df = self.pipeline.predict_df(
            context_df,
            prediction_length=horizon,
            quantile_levels=[0.1, 0.5, 0.9],
            target="target",
            id_column="item_id",
            timestamp_column="timestamp",
        )
        if "0.5" in prediction_df.columns:
            values = prediction_df["0.5"].to_numpy(dtype=float)
        else:
            values = prediction_df["predictions"].to_numpy(dtype=float)
        return np.clip(values[:horizon], 0.0, 1e6).tolist()

    def _garch_volatility_forecast(self, horizon: int) -> List[float]:
        if self.garch_fit is None:
            if self.series is None or len(self.series) < 2:
                return [1.0] * horizon
            fallback_std = float(np.std(self.series[-30:])) if len(self.series) >= 30 else float(np.std(self.series))
            return [max(0.1, fallback_std)] * horizon

        try:
            garch_forecast = self.garch_fit.forecast(horizon=horizon)
            var = garch_forecast.variance.values.flatten() / (self._garch_residual_scale**2)
            vol = np.sqrt(np.maximum(var, 1e-6))
            # Ensure we return exactly horizon values
            result = vol[:horizon].tolist() if len(vol) >= horizon else (vol.tolist() + [vol[-1]] * (horizon - len(vol)))
            return [max(0.05, min(v, 100.0)) for v in result]
        except Exception as exc:
            logger.warning("GARCH forecast failed, using fallback volatility: %s", exc)
            fallback_std = float(np.std(self.series[-30:])) if self.series is not None and len(self.series) >= 30 else 1.0
            return [max(0.1, fallback_std)] * horizon

    def realized_volatility(self, window: int = 30) -> float:
        if self.series is None or len(self.series) < 2:
            return 0.1
        w = min(window, len(self.series))
        vol = float(np.std(self.series[-w:]))
        return float(np.clip(vol, 0.01, 100.0))

    def monte_carlo(self, horizon: int, n_sim: int = 10000) -> Dict[str, float | int | Dict[str, float]]:
        forecast = self.forecast(horizon)
        mean = np.asarray(forecast.mean, dtype=float)
        vol = np.asarray(forecast.volatility, dtype=float)

        # Ensure arrays are valid
        mean = np.nan_to_num(mean, nan=0.0, posinf=1.0, neginf=0.0)
        vol = np.nan_to_num(vol, nan=0.1, posinf=1.0, neginf=0.05)
        vol = np.maximum(vol, 0.01)  # Ensure min volatility

        rng = np.random.default_rng(seed=42)
        shocks = rng.normal(loc=0.0, scale=1.0, size=(n_sim, horizon))
        paths = np.maximum(0.0, mean + (shocks * vol))
        totals = paths.sum(axis=1)

        # Calculate upper-tail VaR and ES for incident/loss totals.
        totals_sorted = np.sort(totals)
        var_90 = float(np.percentile(totals_sorted, 90))
        var_95 = float(np.percentile(totals_sorted, 95))
        var_99 = float(np.percentile(totals_sorted, 99))

        # Expected shortfall (CVaR): mean of outcomes worse than the 95% VaR.
        tail_95_idx = totals >= var_95
        tail_count = np.sum(tail_95_idx)
        expected_shortfall_95 = float(np.mean(totals[tail_95_idx])) if tail_count > 0 else var_95

        # Extreme event probability against the historical 95th percentile of rolling horizon totals.
        hist_avg = float(np.mean(self.series[-30:])) if self.series is not None and len(self.series) > 0 else 1.0
        if self.series is not None and len(self.series) >= horizon:
            rolling_totals = np.convolve(self.series.astype(float), np.ones(horizon), mode="valid")
            extreme_threshold = float(np.percentile(rolling_totals, 95))
        else:
            extreme_threshold = max(0.1, 1.5 * hist_avg * horizon)
        extreme_probability = float(np.mean(totals > extreme_threshold))

        # Percentiles
        percentiles = {
            "5": float(np.percentile(totals_sorted, 5)),
            "25": float(np.percentile(totals_sorted, 25)),
            "50": float(np.percentile(totals_sorted, 50)),
            "75": float(np.percentile(totals_sorted, 75)),
            "95": float(np.percentile(totals_sorted, 95)),
        }

        return {
            "scenarios": int(n_sim),
            "var_90": float(np.clip(var_90, 0, 1e6)),
            "var_95": float(np.clip(var_95, 0, 1e6)),
            "var_99": float(np.clip(var_99, 0, 1e6)),
            "expected_shortfall_95": float(np.clip(expected_shortfall_95, 0, 1e6)),
            "extreme_probability": float(np.clip(extreme_probability, 0, 1)),
            "percentiles": {k: float(np.clip(v, 0, 1e6)) for k, v in percentiles.items()},
        }
