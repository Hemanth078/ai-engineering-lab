"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "AI Engineering Lab"
    APP_ENV: str = "development"
    DEBUG: bool = True
    SECRET_KEY: str = "dev-insecure-secret-key-change-in-production-32chars"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 120
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    DATABASE_URL: str = "sqlite:///./ai_lab.db"

    REDIS_URL: str = ""
    AWS_S3_BUCKET: str = ""
    AWS_REGION: str = "us-east-1"
    MLFLOW_TRACKING_URI: str = ""

    LLM_PROVIDER: str = "deterministic_demo"  # deterministic_demo | openai_compatible | local_hf
    LLM_MODEL: str = "deterministic-evidence-synthesizer-v1"
    LLM_API_BASE: str = "https://api.openai.com/v1"
    LLM_API_KEY: str = ""
    LLM_TIMEOUT_SECONDS: int = 30

    EMBEDDING_BACKEND: str = "hash_dense_384"  # hash_dense_384 | sentence_transformer
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    RERANKER_ENABLED: bool = False
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    MAX_UPLOAD_SIZE_MB: int = 10
    UPLOAD_DIR: str = "./data/uploads"
    SENTINEL_MODEL_DIR: str = "./data/sentinel_models"

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    def model_post_init(self, __context) -> None:
        if self.DATABASE_URL.startswith("sqlite:///") and not self.DATABASE_URL.startswith("sqlite:////"):
            relative_database = self.DATABASE_URL.removeprefix("sqlite:///")
            database_path = Path(relative_database)
            if not database_path.is_absolute():
                self.DATABASE_URL = f"sqlite:///{(BACKEND_DIR / database_path).resolve().as_posix()}"

    def validate_runtime_security(self) -> None:
        if self.APP_ENV.lower() == "production" and (
            "change-in-production" in self.SECRET_KEY or len(self.SECRET_KEY) < 32
        ):
            raise RuntimeError("Unsafe SECRET_KEY configured for production environment.")

    def ensure_directories(self) -> None:
        Path(self.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.SENTINEL_MODEL_DIR).mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.validate_runtime_security()
    settings.ensure_directories()
    return settings
