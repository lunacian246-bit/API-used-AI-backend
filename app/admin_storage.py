import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Literal

from filelock import FileLock, Timeout
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.storage import StorageBusyError, StorageCorruptionError, StorageError


class UsageRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generation_id: str = Field(min_length=8, max_length=128)
    user_lookup_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    model: str = Field(min_length=1, max_length=100)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    status: Literal["started", "completed", "error", "cancelled"] = "started"
    created_at: datetime
    updated_at: datetime

    @field_validator("created_at", "updated_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("timestamps must include a timezone")
        return value


class UsageStoreState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    records: list[UsageRecord] = Field(default_factory=list)


class AuditRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    administrator_lookup_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    action: str = Field(min_length=1, max_length=100)
    target_lookup_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    target_user_id: str | None = Field(default=None, max_length=64)
    result: Literal["success", "failure"]
    detail: str = Field(default="", max_length=500)

    @field_validator("timestamp")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("timestamps must include a timezone")
        return value


class AuditStoreState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    records: list[AuditRecord] = Field(default_factory=list)


class JsonAdminStore:
    def __init__(self, data_dir: Path, lock_timeout_seconds: float = 10) -> None:
        self.data_dir = data_dir
        self.usage_path = data_dir / "usage.json"
        self.audit_path = data_dir / "audit.json"
        self.usage_backup_path = data_dir / "usage.json.bak"
        self.audit_backup_path = data_dir / "audit.json.bak"
        self.usage_lock = FileLock(str(data_dir / "usage.json.lock"), timeout=lock_timeout_seconds)
        self.audit_lock = FileLock(str(data_dir / "audit.json.lock"), timeout=lock_timeout_seconds)

    @contextmanager
    def _locked(self, lock: FileLock) -> Iterator[None]:
        try:
            with lock:
                yield
        except Timeout:
            raise StorageBusyError("Administrative storage is busy; retry the request.") from None

    def initialize(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self._locked(self.usage_lock):
            state = self._read_usage_unlocked()
            if not self.usage_path.exists():
                self._write_unlocked(self.usage_path, self.usage_backup_path, UsageStoreState())
        with self._locked(self.audit_lock):
            state = self._read_audit_unlocked()
            if not self.audit_path.exists():
                self._write_unlocked(self.audit_path, self.audit_backup_path, AuditStoreState())

    def _read_usage_unlocked(self) -> UsageStoreState:
        if not self.usage_path.exists():
            return UsageStoreState()
        try:
            return UsageStoreState.model_validate_json(self.usage_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError):
            raise StorageCorruptionError("Usage data is unreadable or invalid.") from None

    def _read_audit_unlocked(self) -> AuditStoreState:
        if not self.audit_path.exists():
            return AuditStoreState()
        try:
            return AuditStoreState.model_validate_json(self.audit_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError):
            raise StorageCorruptionError("Audit data is unreadable or invalid.") from None

    def _write_unlocked(self, path: Path, backup_path: Path, state: BaseModel) -> None:
        payload = json.dumps(state.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
        temp_path: Path | None = None
        backup_temp: Path | None = None
        try:
            temp_path = self._write_temp(path, payload)
            if path.exists():
                backup_temp = self._write_temp(path, path.read_text(encoding="utf-8"))
                os.replace(backup_temp, backup_path)
            os.replace(temp_path, path)
        except OSError:
            raise StorageError("Unable to persist administrative JSON data.") from None
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            if backup_temp is not None:
                backup_temp.unlink(missing_ok=True)

    def _write_temp(self, destination: Path, payload: str) -> Path:
        descriptor, name = tempfile.mkstemp(
            prefix=f".{destination.stem}-",
            suffix=".tmp",
            dir=self.data_dir,
        )
        path = Path(name)
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        if os.name == "posix":
            os.chmod(path, 0o600)
        return path

    def record_usage_started(
        self,
        generation_id: str,
        user_lookup_hash: str,
        model: str,
    ) -> None:
        with self._locked(self.usage_lock):
            state = self._read_usage_unlocked()
            now = datetime.now(timezone.utc)
            state.records.append(UsageRecord(
                generation_id=generation_id,
                user_lookup_hash=user_lookup_hash,
                model=model,
                created_at=now,
                updated_at=now,
            ))
            self._write_unlocked(self.usage_path, self.usage_backup_path, state)

    def update_usage(
        self,
        generation_id: str,
        status: Literal["started", "completed", "error", "cancelled"],
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        with self._locked(self.usage_lock):
            state = self._read_usage_unlocked()
            record = next(
                (item for item in reversed(state.records) if item.generation_id == generation_id),
                None,
            )
            if record is None:
                return
            record.status = status
            record.input_tokens = input_tokens
            record.output_tokens = output_tokens
            record.total_tokens = input_tokens + output_tokens
            record.updated_at = datetime.now(timezone.utc)
            self._write_unlocked(self.usage_path, self.usage_backup_path, state)

    def list_usage(self) -> list[UsageRecord]:
        with self._locked(self.usage_lock):
            return [item.model_copy(deep=True) for item in self._read_usage_unlocked().records]

    def append_audit(self, record: AuditRecord) -> None:
        with self._locked(self.audit_lock):
            state = self._read_audit_unlocked()
            state.records.append(record)
            self._write_unlocked(self.audit_path, self.audit_backup_path, state)

    def list_audit(self) -> list[AuditRecord]:
        with self._locked(self.audit_lock):
            return [item.model_copy(deep=True) for item in reversed(self._read_audit_unlocked().records)]
