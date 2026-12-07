from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"
    app_name: str = "Gemma Inspector"
    database_url: str = "sqlite:///./gemma_inspector.db"
    ingest_token: str = ""
    render_external_url: str = ""
    storage_budget_bytes: int = 943_718_400  # 900 MiB; leave room under a 1 GiB branch cap.
    max_artifact_bytes: int = 40 * 1024 * 1024
    max_document_bytes: int = 50 * 1024 * 1024
    max_models_per_run: int = 1500
    max_papers_per_run: int = 50
    max_github_files_per_repo: int = 500
    http_timeout_seconds: int = 35
    user_agent: str = "GemmaInspectorResearch/0.1"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def sqlalchemy_url(self) -> str:
        url = self.database_url
        if url.startswith("postgres://"):
            return url.replace("postgres://", "postgresql+psycopg://", 1)
        if url.startswith("postgresql://") and "+psycopg" not in url:
            return url.replace("postgresql://", "postgresql+psycopg://", 1)
        return url


settings = Settings()
