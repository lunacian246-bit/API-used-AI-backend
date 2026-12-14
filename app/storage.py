import json
import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Literal

from filelock import FileLock, Timeout
from pydantic import BaseModel, ValidationError

from app.crypto import UserIdCrypto, UserIdCryptoError
from app.models import (
    SessionStoreState,
    StoredSession,
    StoredUser,
    UserRole,
    UserStoreState,
)

logger = logging.getLogger(__name__)


class StorageError(RuntimeError):
    pass


class StorageBusyError(StorageError):
    pass


class StorageCorruptionError(StorageError):
    pass


class DuplicateUserError(ValueError):
    pass


class UserNotFoundError(LookupError):
    pass


class LastActiveAdminError(ValueError):
    pass


class JsonUserStore:
    def __init__(
        self,
        data_dir: Path,
        crypto: UserIdCrypto,
        lock_timeout_seconds: float = 10,
    ) -> None:
        self.data_dir = data_dir
        self.path = data_dir / "users.json"
        self.backup_path = data_dir / "users.json.bak"
        self.sessions_path = data_dir / "sessions.json"
        self.sessions_backup_path = data_dir / "sessions.json.bak"
        self._lock = FileLock(str(data_dir / "users.json.lock"), timeout=lock_timeout_seconds)
        self._crypto = crypto

    @contextmanager
    def _locked(self) -> Iterator[None]:
        try:
            with self._lock:
                yield
        except Timeout:
            raise StorageBusyError("User storage is busy; retry the request.") from None

    def initialize(self) -> None:
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            raise StorageError("User storage directory is unavailable.") from None

        with self._locked():
            state = self._read_unlocked()
            self._validate_encrypted_user_ids(state)
            session_state = self._read_sessions_unlocked()
            existing_session_ids = {session.session_id for session in session_state.sessions}
            legacy_sessions = [
                session for session in state.sessions
                if session.session_id not in existing_session_ids
            ]
            if legacy_sessions:
                session_state.sessions.extend(legacy_sessions)
                self._write_sessions_unlocked(session_state)
            if not self.sessions_path.exists():
                self._write_sessions_unlocked(session_state)
            has_admin = any(user.role is UserRole.ADMIN for user in state.users)
            admin_flag_changed = has_admin and not state.initial_admin_created
            if admin_flag_changed:
                state.initial_admin_created = True
            if not self.path.exists() or state.sessions or admin_flag_changed:
                self._write_unlocked(state)

    def _read_unlocked(self) -> UserStoreState:
        if not self.path.exists():
            return UserStoreState()
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            return UserStoreState.model_validate(payload)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError):
            raise StorageCorruptionError(
                "The user store is unreadable or has an invalid schema. "
                "The backup was preserved; restore it manually after inspection."
            ) from None

    def _validate_encrypted_user_ids(self, state: UserStoreState) -> None:
        for user in state.users:
            try:
                user_id = self._crypto.decrypt_user_id(user.encrypted_user_id)
                expected_hash = self._crypto.lookup_hash(user_id)
            except UserIdCryptoError:
                raise StorageCorruptionError(
                    "The configured keys cannot authenticate stored user data."
                ) from None
            if not self._crypto.matches(expected_hash, user.user_id_lookup_hash):
                raise StorageCorruptionError(
                    "The configured keys do not match the stored user identities."
                )

    def _write_unlocked(self, state: UserStoreState) -> None:
        self._write_json_unlocked(self.path, self.backup_path, state)

    def _write_sessions_unlocked(self, state: SessionStoreState) -> None:
        self._write_json_unlocked(self.sessions_path, self.sessions_backup_path, state)

    def _write_json_unlocked(
        self,
        path: Path,
        backup_path: Path,
        state: BaseModel,
    ) -> None:
        exclude = {"sessions"} if isinstance(state, UserStoreState) else None
        payload = json.dumps(
            state.model_dump(mode="json", exclude=exclude),
            ensure_ascii=False,
            indent=2,
        ) + "\n"
        primary_temp: Path | None = None
        backup_temp: Path | None = None
        try:
            primary_temp = self._write_temp(payload.encode("utf-8"), f".{path.stem}-")
            if path.exists():
                backup_temp = self._copy_temp(path, f".{path.stem}-backup-")
                os.replace(backup_temp, backup_path)
                backup_temp = None
            os.replace(primary_temp, path)
            primary_temp = None
            self._fsync_directory()
        except OSError:
            raise StorageError("Unable to persist the user store atomically.") from None
        finally:
            self._remove_temp(primary_temp)
            self._remove_temp(backup_temp)

    def _read_sessions_unlocked(self) -> SessionStoreState:
        if not self.sessions_path.exists():
            return SessionStoreState()
        try:
            payload = json.loads(self.sessions_path.read_text(encoding="utf-8"))
            return SessionStoreState.model_validate(payload)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError):
            raise StorageCorruptionError(
                "The session store is unreadable or has an invalid schema."
            ) from None

    def _write_temp(self, content: bytes, prefix: str) -> Path:
        descriptor, name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=self.data_dir)
        path = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as file:
                file.write(content)
                file.flush()
                os.fsync(file.fileno())
            self._set_private_permissions(path)
            return path
        except OSError:
            self._remove_temp(path)
            raise

    def _copy_temp(self, source: Path, prefix: str) -> Path:
        descriptor, name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=self.data_dir)
        path = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as copy:
                with source.open("rb") as original:
                    shutil.copyfileobj(original, copy)
                copy.flush()
                os.fsync(copy.fileno())
            self._set_private_permissions(path)
            return path
        except OSError:
            self._remove_temp(path)
            raise

    @staticmethod
    def _set_private_permissions(path: Path) -> None:
        if os.name == "posix":
            os.chmod(path, 0o600)

    @staticmethod
    def _remove_temp(path: Path | None) -> None:
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Unable to remove a temporary user-store file.")

    def _fsync_directory(self) -> None:
        if os.name == "posix":
            descriptor = os.open(self.data_dir, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)

    @staticmethod
    def _find_user(state: UserStoreState, lookup_hash: str) -> StoredUser | None:
        for user in state.users:
            if UserIdCrypto.matches(user.user_id_lookup_hash, lookup_hash):
                return user
        return None

    def has_active_admin(self) -> bool:
        with self._locked():
            state = self._read_unlocked()
            return any(
                user.role is UserRole.ADMIN and user.is_active
                for user in state.users
            )

    def list_users(self) -> list[StoredUser]:
        with self._locked():
            state = self._read_unlocked()
            return sorted(state.users, key=lambda user: user.created_at)

    def find_user_by_id(self, user_id: str) -> StoredUser | None:
        lookup_hash = self._crypto.lookup_hash(user_id)
        with self._locked():
            user = self._find_user(self._read_unlocked(), lookup_hash)
            return user.model_copy(deep=True) if user is not None else None

    def create_user(
        self,
        user_id: str,
        password_hash: str,
        role: UserRole,
    ) -> StoredUser:
        lookup_hash = self._crypto.lookup_hash(user_id)
        with self._locked():
            state = self._read_unlocked()
            if self._find_user(state, lookup_hash) is not None:
                raise DuplicateUserError("A user with this ID already exists.")
            now = datetime.now(timezone.utc)
            user = StoredUser(
                user_id_lookup_hash=lookup_hash,
                encrypted_user_id=self._crypto.encrypt_user_id(user_id),
                password_hash=password_hash,
                role=role,
                is_active=True,
                created_at=now,
                updated_at=now,
            )
            state.users.append(user)
            if role is UserRole.ADMIN:
                state.initial_admin_created = True
            self._write_unlocked(state)
            return user.model_copy(deep=True)

    def bootstrap_initial_admin(
        self,
        user_id: str,
        password_hash: str,
    ) -> Literal["created", "already_configured", "users_exist", "completed"]:
        lookup_hash = self._crypto.lookup_hash(user_id)
        with self._locked():
            state = self._read_unlocked()
            if state.initial_admin_created:
                return "completed"
            if any(user.role is UserRole.ADMIN for user in state.users):
                state.initial_admin_created = True
                self._write_unlocked(state)
                return "already_configured"
            if state.users:
                return "users_exist"
            now = datetime.now(timezone.utc)
            state.users.append(
                StoredUser(
                    user_id_lookup_hash=lookup_hash,
                    encrypted_user_id=self._crypto.encrypt_user_id(user_id),
                    password_hash=password_hash,
                    role=UserRole.ADMIN,
                    is_active=True,
                    created_at=now,
                    updated_at=now,
                )
            )
            state.initial_admin_created = True
            self._write_unlocked(state)
            return "created"

    def set_user_active(self, user_id: str, is_active: bool) -> StoredUser:
        lookup_hash = self._crypto.lookup_hash(user_id)
        with self._locked():
            state = self._read_unlocked()
            user = self._find_user(state, lookup_hash)
            if user is None:
                raise UserNotFoundError("User not found.")
            if (
                user.role is UserRole.ADMIN
                and user.is_active
                and not is_active
                and sum(item.role is UserRole.ADMIN and item.is_active for item in state.users) <= 1
            ):
                raise LastActiveAdminError("The last active admin cannot be disabled.")
            if user.is_active == is_active:
                return user.model_copy(deep=True)
            user.is_active = is_active
            user.updated_at = datetime.now(timezone.utc)
            if not is_active:
                session_state = self._read_sessions_unlocked()
                for session in session_state.sessions:
                    if session.user_id_lookup_hash == lookup_hash:
                        session.revoked = True
                self._write_sessions_unlocked(session_state)
            self._write_unlocked(state)
            return user.model_copy(deep=True)

    def update_user(
        self,
        user_id: str,
        *,
        role: UserRole | None = None,
        is_active: bool | None = None,
        password_hash: str | None = None,
    ) -> StoredUser:
        lookup_hash = self._crypto.lookup_hash(user_id)
        with self._locked():
            state = self._read_unlocked()
            user = self._find_user(state, lookup_hash)
            if user is None:
                raise UserNotFoundError("User not found.")

            if (
                role is UserRole.USER
                and user.role is UserRole.ADMIN
                and sum(item.role is UserRole.ADMIN and item.is_active for item in state.users) <= 1
            ):
                raise LastActiveAdminError("The last active admin role cannot be removed.")

            if is_active is False or password_hash is not None:
                if (
                    is_active is False
                    and user.role is UserRole.ADMIN
                    and user.is_active
                    and sum(item.role is UserRole.ADMIN and item.is_active for item in state.users) <= 1
                ):
                    raise LastActiveAdminError("The last active admin cannot be disabled.")
                session_state = self._read_sessions_unlocked()
                for session in session_state.sessions:
                    if session.user_id_lookup_hash == lookup_hash:
                        session.revoked = True
                self._write_sessions_unlocked(session_state)

            if role is not None:
                user.role = role
            if is_active is not None:
                user.is_active = is_active
            if password_hash is not None:
                user.password_hash = password_hash
            user.updated_at = datetime.now(timezone.utc)
            self._write_unlocked(state)
            return user.model_copy(deep=True)

    def delete_user(self, user_id: str) -> None:
        lookup_hash = self._crypto.lookup_hash(user_id)
        with self._locked():
            state = self._read_unlocked()
            user = self._find_user(state, lookup_hash)
            if user is None:
                raise UserNotFoundError("User not found.")
            if (
                user.role is UserRole.ADMIN
                and user.is_active
                and sum(item.role is UserRole.ADMIN and item.is_active for item in state.users) <= 1
            ):
                raise LastActiveAdminError("The last active admin cannot be deleted.")
            state.users.remove(user)
            session_state = self._read_sessions_unlocked()
            session_state.sessions = [
                session
                for session in session_state.sessions
                if session.user_id_lookup_hash != lookup_hash
            ]
            self._write_sessions_unlocked(session_state)
            self._write_unlocked(state)

    def create_session(
        self,
        user_id_lookup_hash: str,
        expected_password_hash: str,
        session: StoredSession,
    ) -> StoredUser | None:
        with self._locked():
            user_state = self._read_unlocked()
            user = self._find_user(user_state, user_id_lookup_hash)
            if (
                user is None
                or not user.is_active
                or user.password_hash != expected_password_hash
            ):
                return None
            now = datetime.now(timezone.utc)
            session_state = self._read_sessions_unlocked()
            session_state.sessions = [
                item for item in session_state.sessions
                if not item.revoked and item.expires_at > now
            ]
            session_state.sessions.append(session)
            self._write_sessions_unlocked(session_state)
            return user.model_copy(deep=True)

    def get_user_for_session(
        self,
        session_id: str,
        user_id_lookup_hash: str,
    ) -> StoredUser | None:
        with self._locked():
            user_state = self._read_unlocked()
            session_state = self._read_sessions_unlocked()
            now = datetime.now(timezone.utc)
            session = next(
                (
                    item
                    for item in session_state.sessions
                    if item.session_id == session_id
                    and UserIdCrypto.matches(item.user_id_lookup_hash, user_id_lookup_hash)
                ),
                None,
            )
            user = self._find_user(user_state, user_id_lookup_hash)
            if (
                session is None
                or session.revoked
                or session.expires_at <= now
                or user is None
                or not user.is_active
            ):
                return None
            return user.model_copy(deep=True)

    def rotate_session(
        self,
        session_id: str,
        user_id_lookup_hash: str,
        old_refresh_jti_hash: str,
        new_refresh_jti_hash: str,
        expires_at: datetime,
    ) -> StoredUser | None:
        with self._locked():
            user_state = self._read_unlocked()
            session_state = self._read_sessions_unlocked()
            session = next(
                (
                    item
                    for item in session_state.sessions
                    if item.session_id == session_id
                    and UserIdCrypto.matches(item.user_id_lookup_hash, user_id_lookup_hash)
                ),
                None,
            )
            user = self._find_user(user_state, user_id_lookup_hash)
            if (
                session is None
                or session.revoked
                or session.expires_at <= datetime.now(timezone.utc)
                or not UserIdCrypto.matches(session.refresh_jti_hash, old_refresh_jti_hash)
                or user is None
                or not user.is_active
            ):
                return None
            session.refresh_jti_hash = new_refresh_jti_hash
            session.expires_at = expires_at
            self._write_sessions_unlocked(session_state)
            return user.model_copy(deep=True)

    def revoke_session(self, session_id: str, user_id_lookup_hash: str) -> bool:
        with self._locked():
            session_state = self._read_sessions_unlocked()
            session = next(
                (
                    item
                    for item in session_state.sessions
                    if item.session_id == session_id
                    and UserIdCrypto.matches(item.user_id_lookup_hash, user_id_lookup_hash)
                ),
                None,
            )
            if session is None or session.revoked:
                return False
            session.revoked = True
            self._write_sessions_unlocked(session_state)
            return True

    def decrypt_user_id(self, user: StoredUser) -> str:
        try:
            user_id = self._crypto.decrypt_user_id(user.encrypted_user_id)
            if not UserIdCrypto.matches(
                self._crypto.lookup_hash(user_id),
                user.user_id_lookup_hash,
            ):
                raise UserIdCryptoError("Encrypted user ID does not match its lookup hash.")
            return user_id
        except UserIdCryptoError:
            raise StorageCorruptionError("Stored user identity failed integrity validation.") from None
