from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    port: int = 8000
    base_rate: float = 0.02
    jwt_secret: str = ""
    openweather_api_key: str = ""
    openrouteservice_api_key: str = ""
    serper_api_key: str = ""
    model_path: str = "./app/models/risk_model.pkl"
    forecast_backtest_report_path: str = "./app/models/forecast_backtest_report.json"
    historical_data_path: str = "./data/global_supply_chain_risk_2026.csv"
    chronos_model_name: str = "amazon/chronos-2"
    chronos_local_files_only: bool = False
    monte_carlo_scenarios: int = 10000
    garch_p: int = 1
    garch_q: int = 1
    gdelt_cache_ttl_seconds: int = 14400
    serper_cache_ttl_seconds: int = 1800
    external_api_timeout_seconds: float = 10.0
    external_api_retries: int = 2
    external_api_backoff_seconds: float = 0.5
    enable_chronos: bool = True

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
