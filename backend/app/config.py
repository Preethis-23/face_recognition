from pydantic import BaseSettings


class Settings(BaseSettings):
    app_name: str = "Face Recognition Backend"
    api_prefix: str = "/api"
    secret_key: str = "change-me"
    access_token_expire_minutes: int = 60 * 24
    database_url: str = "sqlite:///./face_recognition.db"
    cors_origins: list[str] = ["http://localhost:8000", "http://localhost:8501", "http://127.0.0.1:8501"]
    auth_disabled: bool = True

    class Config:
        env_file = ".env"
        case_sensitive = False


def get_settings() -> Settings:
    return Settings()
