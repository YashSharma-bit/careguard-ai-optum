from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "CareGuard AI"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    knowledge_base_dir: Path = Path(__file__).resolve().parent.parent / "knowledge_base"
    hitl_confidence_threshold: float = 0.35

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
