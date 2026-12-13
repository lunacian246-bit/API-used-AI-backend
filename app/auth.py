import hashlib
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from app.crypto import UserIdCrypto
from app.models import StoredSession, StoredUser, UserRole
from app.settings import Settings
from app.storage import (
    DuplicateUserError,
    JsonUserStore,
)

_TOKEN_ISSUER = "personal-ai-chat"
_TOKEN_AUDIENCE = "personal-ai-chat-api"
_PASSWORD_HASHER = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=2,
    hash_len=32,
    salt_len=16,
    type=Type.ID,
)
_DUMMY_PASSWORD_HASH = _PASSWORD_HASHER.hash(secrets.token_urlsafe(32))


class InvalidCredentialsError(ValueError):
    pass


class AuthService:
    def __init__(
        self,
        settings: Settings,
        store: JsonUserStore,
        crypto: UserIdCrypto,
        jwt_secret_key: bytes,
    ) -> None:
        self._settings = settings
        self._store = store
        self._crypto = crypto
        self._jwt_key = jwt_secret_key

    @staticmethod
    def hash_password(password: str) -> str:
        return _PASSWORD_HASHER.hash(password)

    @staticmethod
    def _verify_password(password_hash: str, password: str) -> bool:
        try:
            return _PASSWORD_HASHER.verify(password_hash, password)
        except (InvalidHashError, VerificationError, VerifyMismatchError):
            return False

    @staticmethod
    def _hash_jti(jti: str) -> str:
        return hashlib.sha256(jti.encode("utf-8")).hexdigest()

    def bootstrap_initial_admin(self, user_id: str, password: str) -> str:
        return self._store.bootstrap_initial_admin(
            user_id,
            self.hash_password(password),
        )

    def create_user(self, user_id: str, password: str, role: UserRole) -> StoredUser:
        return self._store.create_user(
            user_id,
            self.hash_password(password),
            role,
        )

    def login(self, user_id: str, password: str) -> dict[str, Any]:
        user = self._store.find_user_by_id(user_id)
        password_hash = user.password_hash if user is not None else _DUMMY_PASSWORD_HASH
        valid_password = self._verify_password(password_hash, password)
        if user is None or not valid_password or not user.is_active:
            raise InvalidCredentialsError("Invalid credentials.")
        return self._issue_session(user)

    def refresh(self, refresh_token: str) -> dict[str, Any]:
        claims = self._decode_token(refresh_token)
        if claims.get("typ") != "refresh":
            raise InvalidCredentialsError("Invalid refresh token.")
        session_id = claims.get("sid")
        user_lookup_hash = claims.get("sub")
        jti = claims.get("jti")
        if not all(isinstance(value, str) and value for value in (session_id, user_lookup_hash, jti)):
            raise InvalidCredentialsError("Invalid refresh token.")

        now = datetime.now(timezone.utc)
        refresh_expires = now + timedelta(days=self._settings.refresh_token_days)
        next_jti = secrets.token_urlsafe(32)
        user = self._store.rotate_session(
            session_id,
            user_lookup_hash,
            self._hash_jti(jti),
            self._hash_jti(next_jti),
            refresh_expires,
        )
        if user is None:
            raise InvalidCredentialsError("Invalid refresh token.")
        return self._token_response(user, session_id, next_jti, now, refresh_expires)

    def authenticate_access_token(self, access_token: str) -> tuple[StoredUser, str]:
        claims = self._decode_token(access_token)
        if claims.get("typ") != "access":
            raise InvalidCredentialsError("Invalid access token.")
        session_id = claims.get("sid")
        user_lookup_hash = claims.get("sub")
        if not all(isinstance(value, str) and value for value in (session_id, user_lookup_hash)):
            raise InvalidCredentialsError("Invalid access token.")
        user = self._store.get_user_for_session(session_id, user_lookup_hash)
        if user is None:
            raise InvalidCredentialsError("Invalid access token.")
        return user, session_id

    def logout(self, user: StoredUser, session_id: str) -> None:
        if not self._store.revoke_session(session_id, user.user_id_lookup_hash):
            raise InvalidCredentialsError("Invalid access token.")

    def public_user(self, user: StoredUser) -> dict[str, Any]:
        return {
            "user_id": self._store.decrypt_user_id(user),
            "role": user.role,
            "is_active": user.is_active,
            "created_at": user.created_at,
        }

    def _issue_session(self, user: StoredUser) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        session_id = uuid.uuid4().hex
        refresh_jti = secrets.token_urlsafe(32)
        refresh_expires = now + timedelta(days=self._settings.refresh_token_days)
        session = StoredSession(
            session_id=session_id,
            user_id_lookup_hash=user.user_id_lookup_hash,
            refresh_jti_hash=self._hash_jti(refresh_jti),
            expires_at=refresh_expires,
        )
        current_user = self._store.create_session(
            user.user_id_lookup_hash,
            user.password_hash,
            session,
        )
        if current_user is None:
            raise InvalidCredentialsError("Invalid credentials.")
        return self._token_response(
            current_user,
            session_id,
            refresh_jti,
            now,
            refresh_expires,
        )

    def _token_response(
        self,
        user: StoredUser,
        session_id: str,
        refresh_jti: str,
        now: datetime,
        refresh_expires: datetime,
    ) -> dict[str, Any]:
        access_expires = now + timedelta(minutes=self._settings.access_token_minutes)
        access_token = self._encode_token(
            user.user_id_lookup_hash,
            session_id,
            "access",
            secrets.token_urlsafe(24),
            now,
            access_expires,
        )
        refresh_token = self._encode_token(
            user.user_id_lookup_hash,
            session_id,
            "refresh",
            refresh_jti,
            now,
            refresh_expires,
        )
        return {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "token_type": "bearer",
            "expires_in": self._settings.access_token_minutes * 60,
            "refresh_expires_in": self._settings.refresh_token_days * 86400,
            "user": self.public_user(user),
        }

    def _encode_token(
        self,
        subject: str,
        session_id: str,
        token_type: str,
        jti: str,
        issued_at: datetime,
        expires_at: datetime,
    ) -> str:
        payload = {
            "iss": _TOKEN_ISSUER,
            "aud": _TOKEN_AUDIENCE,
            "sub": subject,
            "sid": session_id,
            "typ": token_type,
            "jti": jti,
            "iat": issued_at,
            "exp": expires_at,
        }
        return jwt.encode(payload, self._jwt_key, algorithm="HS256")

    def _decode_token(self, token: str) -> dict[str, Any]:
        try:
            return jwt.decode(
                token,
                self._jwt_key,
                algorithms=["HS256"],
                issuer=_TOKEN_ISSUER,
                audience=_TOKEN_AUDIENCE,
                options={
                    "require": ["iss", "aud", "sub", "sid", "typ", "jti", "iat", "exp"],
                },
            )
        except jwt.InvalidTokenError:
            raise InvalidCredentialsError("Invalid or expired token.") from None
