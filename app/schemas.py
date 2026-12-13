from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from app.models import UserRole

UserId = Annotated[
    str,
    Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$"),
]


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: UserId
    password: SecretStr

    @field_validator("password")
    @classmethod
    def validate_login_password_size(cls, value: SecretStr) -> SecretStr:
        if not 1 <= len(value.get_secret_value()) <= 1024:
            raise ValueError("Password must be between 1 and 1024 characters.")
        return value


class RefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refresh_token: SecretStr


class CreateUserRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: UserId
    password: SecretStr
    role: UserRole = UserRole.USER

    @field_validator("password")
    @classmethod
    def validate_new_password(cls, value: SecretStr) -> SecretStr:
        if not 12 <= len(value.get_secret_value()) <= 1024:
            raise ValueError("Password must be between 12 and 1024 characters.")
        return value


class UserStatusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: UserId
    is_active: bool


class DeleteUserRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: UserId


class UserResponse(BaseModel):
    user_id: str
    role: UserRole
    is_active: bool
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str
    expires_in: int
    refresh_expires_in: int
    user: UserResponse


class ChatContextMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=32_000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, max_length=100)
    generation_id: str = Field(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9._-]+$")
    messages: list[ChatContextMessage] = Field(min_length=1, max_length=100)


class ModelResponse(BaseModel):
    id: str
    display_name: str
    provider: str


class EditUserRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: UserId
    role: UserRole | None = None
    is_active: bool | None = None
    password: SecretStr | None = None

    @field_validator("password")
    @classmethod
    def validate_edit_password(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        if not 12 <= len(value.get_secret_value()) <= 1024:
            raise ValueError("Password must be between 12 and 1024 characters.")
        return value


class UsageSummaryResponse(BaseModel):
    requests: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float


class UsageByModelResponse(BaseModel):
    model: str
    requests: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float


class UsageByUserResponse(BaseModel):
    user_id: str
    requests: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float


class AuditResponse(BaseModel):
    timestamp: datetime
    administrator_user_id: str
    action: str
    target_user_id: str | None
    result: str
    detail: str
