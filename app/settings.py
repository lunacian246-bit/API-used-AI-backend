import re
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_BACKEND_DIR = Path(__file__).resolve().parents[1]
_KEY_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
_USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$")


class Settings(BaseSettings):
    app_name: str = "Personal AI Chat API"
    frontend_url: str = "http://localhost:3000"
    environment: Literal["development", "test", "production"] = "development"
    data_dir: Path = Field(
        default=Path("data"),
        validation_alias=AliasChoices("DATA_DIR", "STORAGE_DIR"),
    )
    cors_origins: str | None = None
    user_id_encryption_key: SecretStr | None = None
    user_id_lookup_key: SecretStr | None = None
    jwt_secret_key: SecretStr | None = None
    access_token_minutes: int = 15
    refresh_token_days: int = 7
    storage_lock_timeout_seconds: float = 10
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    openai_timeout_seconds: float = 60
    openai_context_messages: int = 20
    openai_default_model: str = "gpt-4o-mini"
    initial_admin_user_id: str | None = None
    initial_admin_password: SecretStr | None = None

    model_config = SettingsConfigDict(
        env_file=_BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    @field_validator(
        "user_id_encryption_key",
        "user_id_lookup_key",
        "jwt_secret_key",
        mode="before",
    )
    @classmethod
    def validate_key(cls, value: object) -> SecretStr | None:
        if value is None or value == "":
            return None
        secret = value.get_secret_value() if isinstance(value, SecretStr) else str(value)
        if not _KEY_PATTERN.fullmatch(secret):
            raise ValueError("must be exactly 64 hexadecimal characters (32 bytes)")
        return SecretStr(secret)

    @field_validator("openai_api_key", mode="before")
    @classmethod
    def empty_openai_key_is_unset(cls, value: object) -> object:
        if value is None or value == "":
            return None
        if isinstance(value, SecretStr):
            secret = value.get_secret_value()
        else:
            secret = str(value)
        return SecretStr(secret) if secret else None

    @field_validator("openai_base_url", mode="before")
    @classmethod
    def empty_openai_base_url_is_unset(cls, value: object) -> object:
        if value is None or value == "":
            return None
        return str(value)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def empty_cors_origins_is_unset(cls, value: object) -> object:
        if value is None or value == "":
            return None
        return str(value)

    @field_validator("initial_admin_user_id", mode="before")
    @classmethod
    def empty_admin_id_is_unset(cls, value: object) -> object:
        if value == "":
            return None
        return value

    @field_validator("initial_admin_password", mode="before")
    @classmethod
    def empty_admin_password_is_unset(cls, value: object) -> object:
        if value == "":
            return None
        return value

    @field_validator("initial_admin_user_id")
    @classmethod
    def validate_admin_id(cls, value: str | None) -> str | None:
        if value is not None and not _USER_ID_PATTERN.fullmatch(value):
            raise ValueError("must be 3-64 letters, digits, dots, underscores, or hyphens")
        return value

    @field_validator("access_token_minutes")
    @classmethod
    def validate_access_token_lifetime(cls, value: int) -> int:
        if not 1 <= value <= 1440:
            raise ValueError("must be between 1 and 1440")
        return value

    @field_validator("refresh_token_days")
    @classmethod
    def validate_refresh_token_lifetime(cls, value: int) -> int:
        if not 1 <= value <= 90:
            raise ValueError("must be between 1 and 90")
        return value

    @field_validator("storage_lock_timeout_seconds")
    @classmethod
    def validate_lock_timeout(cls, value: float) -> float:
        if not 0 < value <= 120:
            raise ValueError("must be greater than 0 and no more than 120")
        return value

    @field_validator("openai_timeout_seconds")
    @classmethod
    def validate_openai_timeout(cls, value: float) -> float:
        if not 1 <= value <= 300:
            raise ValueError("must be between 1 and 300 seconds")
        return value

    @field_validator("openai_context_messages")
    @classmethod
    def validate_context_messages(cls, value: int) -> int:
        if not 2 <= value <= 100:
            raise ValueError("must be between 2 and 100")
        return value

    @model_validator(mode="after")
    def validate_initial_admin(self) -> "Settings":
        if (self.initial_admin_user_id is None) != (self.initial_admin_password is None):
            raise ValueError("INITIAL_ADMIN_USER_ID and INITIAL_ADMIN_PASSWORD must be set together")
        if self.initial_admin_password is not None:
            password = self.initial_admin_password.get_secret_value()
            if not 12 <= len(password) <= 1024:
                raise ValueError("INITIAL_ADMIN_PASSWORD must be between 12 and 1024 characters")
        if self.environment == "production":
            insecure_origins = [
                origin for origin in self.allowed_frontend_origins()
                if not origin.startswith("https://")
            ]
            if insecure_origins:
                raise ValueError("Production CORS origins must use HTTPS")
        return self

    def allowed_frontend_origins(self) -> list[str]:
        configured = self.cors_origins or self.frontend_url
        origins = [
            origin.strip().rstrip("/")
            for origin in configured.split(",")
            if origin.strip()
        ]
        return list(dict.fromkeys(origins))

    def security_key_bytes(self) -> tuple[bytes, bytes, bytes]:
        configured = (
            ("USER_ID_ENCRYPTION_KEY", self.user_id_encryption_key),
            ("USER_ID_LOOKUP_KEY", self.user_id_lookup_key),
            ("JWT_SECRET_KEY", self.jwt_secret_key),
        )
        missing = [name for name, value in configured if value is None]
        if missing:
            raise RuntimeError(
                "Missing required security environment variables: " + ", ".join(missing)
            )
        return (
            self._decode_security_key("USER_ID_ENCRYPTION_KEY", self.user_id_encryption_key),
            self._decode_security_key("USER_ID_LOOKUP_KEY", self.user_id_lookup_key),
            self._decode_security_key("JWT_SECRET_KEY", self.jwt_secret_key),
        )

    @staticmethod
    def _decode_security_key(name: str, value: SecretStr | None) -> bytes:
        if value is None:
            raise RuntimeError(f"{name} is required.")
        return bytes.fromhex(value.get_secret_value())
