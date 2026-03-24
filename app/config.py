from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    port: int = 8000
    base_rate: float = 0.02
    jwt_secret: str = ""
    openweather_api_key: str = ""
    openrouteservice_api_key: str = ""
    gdelt_api_key: str = ""
    model_path: str = "./app/models/risk_model.pkl"
    historical_data_path: str = "./data/historical_incidents.csv"
    chronos_model_name: str = "amazon/chronos-t5-small"
    monte_carlo_scenarios: int = 10000
    garch_p: int = 1
    garch_q: int = 1
    gdelt_cache_ttl_seconds: int = 14400
    external_api_timeout_seconds: float = 10.0
    external_api_retries: int = 2
    external_api_backoff_seconds: float = 0.5
    enable_chronos: bool = True

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
