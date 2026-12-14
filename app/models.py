from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class UserRole(str, Enum):
    ADMIN = "admin"
    USER = "user"


class StoredUser(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id_lookup_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    encrypted_user_id: str = Field(
        min_length=40,
        max_length=512,
        pattern=r"^[A-Za-z0-9_-]+={0,2}$",
    )
    password_hash: str = Field(pattern=r"^\$argon2id\$")
    role: UserRole
    is_active: bool
    created_at: datetime
    updated_at: datetime

    @field_validator("created_at", "updated_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("timestamps must include a timezone")
        return value


class StoredSession(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    user_id_lookup_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    refresh_jti_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    expires_at: datetime
    revoked: bool = False

    @field_validator("expires_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("timestamps must include a timezone")
        return value


class UserStoreState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    initial_admin_created: bool = False
    users: list[StoredUser] = Field(default_factory=list)
    sessions: list[StoredSession] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_records(self) -> "UserStoreState":
        user_hashes = [user.user_id_lookup_hash for user in self.users]
        if len(user_hashes) != len(set(user_hashes)):
            raise ValueError("duplicate user lookup hashes")

        session_ids = [session.session_id for session in self.sessions]
        if len(session_ids) != len(set(session_ids)):
            raise ValueError("duplicate session IDs")

        known_users = set(user_hashes)
        if any(session.user_id_lookup_hash not in known_users for session in self.sessions):
            raise ValueError("session references an unknown user")
        return self


class SessionStoreState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    sessions: list[StoredSession] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_sessions(self) -> "SessionStoreState":
        session_ids = [session.session_id for session in self.sessions]
        if len(session_ids) != len(set(session_ids)):
            raise ValueError("duplicate session IDs")
        return self
