import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from argon2 import PasswordHasher

from app.crypto import UserIdCrypto
from app.models import UserRole
from app.storage import (
    DuplicateUserError,
    JsonUserStore,
    StorageCorruptionError,
)


def make_crypto(encryption_key: str = "11" * 32) -> UserIdCrypto:
    return UserIdCrypto(
        UserIdCrypto.decode_key(encryption_key),
        UserIdCrypto.decode_key("22" * 32),
    )


def test_backup_is_kept_and_corrupt_json_is_not_silently_reset(tmp_path):
    store = JsonUserStore(tmp_path, make_crypto())
    store.initialize()
    password_hash = PasswordHasher().hash("AUserPassword!234")
    store.create_user("ordinary", password_hash, UserRole.USER)
    store.set_user_active("ordinary", False)

    backup_path = tmp_path / "users.json.bak"
    backup = json.loads(backup_path.read_text(encoding="utf-8"))
    assert backup["users"][0]["is_active"] is True

    store.path.write_text("{ invalid json", encoding="utf-8")
    with pytest.raises(StorageCorruptionError):
        store.initialize()
    assert backup_path.exists()
    assert store.path.read_text(encoding="utf-8") == "{ invalid json"


def test_wrong_encryption_key_fails_without_replacing_existing_data(tmp_path):
    store = JsonUserStore(tmp_path, make_crypto())
    store.initialize()
    store.create_user("ordinary", PasswordHasher().hash("AUserPassword!234"), UserRole.USER)
    original = store.path.read_bytes()

    wrong_key_store = JsonUserStore(tmp_path, make_crypto("44" * 32))
    with pytest.raises(StorageCorruptionError):
        wrong_key_store.initialize()
    assert store.path.read_bytes() == original


def test_concurrent_writes_are_serialized_and_duplicate_ids_are_atomic(tmp_path):
    crypto = make_crypto()
    stores = [JsonUserStore(tmp_path, crypto) for _ in range(8)]
    stores[0].initialize()
    password_hash = PasswordHasher().hash("AUserPassword!234")

    def create(index: int) -> str:
        try:
            stores[index].create_user(
                f"user-{index}",
                password_hash,
                UserRole.USER,
            )
            return "created"
        except DuplicateUserError:
            return "duplicate"

    with ThreadPoolExecutor(max_workers=8) as executor:
        assert list(executor.map(create, range(8))) == ["created"] * 8

    def create_duplicate(_: int) -> str:
        try:
            stores[0].create_user("same-user", password_hash, UserRole.USER)
            return "created"
        except DuplicateUserError:
            return "duplicate"

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(create_duplicate, range(8)))

    assert results.count("created") == 1
    assert results.count("duplicate") == 7
    assert len(stores[0].list_users()) == 9


def test_last_active_admin_cannot_be_disabled_or_deleted(tmp_path):
    store = JsonUserStore(tmp_path, make_crypto())
    store.initialize()
    store.bootstrap_initial_admin(
        "root",
        PasswordHasher().hash("AdminPassword!234"),
    )

    with pytest.raises(ValueError):
        store.set_user_active("root", False)
    with pytest.raises(ValueError):
        store.delete_user("root")
