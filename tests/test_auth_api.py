import json
import time

import jwt
import pytest
from argon2 import PasswordHasher
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.crypto import UserIdCrypto
from app.main import create_app
from app.settings import Settings


ADMIN_PASSWORD = "AdminPassword!234"
USER_PASSWORD = "AUserPassword!234"


def login(client: TestClient, user_id: str, password: str = ADMIN_PASSWORD) -> dict:
    response = client.post(
        "/api/auth/login",
        json={"user_id": user_id, "password": password},
    )
    assert response.status_code == 200
    return response.json()


def authorization(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_cors_allows_configured_frontend_origin(client):
    response = client.options(
        "/api/auth/login",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_admin_can_create_encrypted_user_and_duplicate_ids_are_rejected(client, settings):
    admin = login(client, "root")
    response = client.post(
        "/api/admin/users",
        headers=authorization(admin["access_token"]),
        json={"user_id": "Alice-1", "password": USER_PASSWORD, "role": "user"},
    )
    assert response.status_code == 201
    assert response.json()["user_id"] == "Alice-1"

    raw_store = (settings.data_dir / "users.json").read_text(encoding="utf-8")
    assert "Alice-1" not in raw_store
    assert USER_PASSWORD not in raw_store
    stored = json.loads(raw_store)
    encrypted_user = next(
        user for user in stored["users"]
        if user["role"] == "user"
    )
    crypto = UserIdCrypto(
        UserIdCrypto.decode_key("11" * 32),
        UserIdCrypto.decode_key("22" * 32),
    )
    assert crypto.decrypt_user_id(encrypted_user["encrypted_user_id"]) == "Alice-1"
    assert PasswordHasher().verify(encrypted_user["password_hash"], USER_PASSWORD)
    listed = client.get(
        "/api/admin/users",
        headers=authorization(admin["access_token"]),
    )
    assert [user["user_id"] for user in listed.json()] == ["root", "Alice-1"]

    duplicate = client.post(
        "/api/admin/users",
        headers=authorization(admin["access_token"]),
        json={"user_id": "alice-1", "password": USER_PASSWORD},
    )
    assert duplicate.status_code == 409


def test_user_cannot_create_or_list_users_and_has_only_own_profile(client):
    admin = login(client, "root")
    created = client.post(
        "/api/admin/users",
        headers=authorization(admin["access_token"]),
        json={"user_id": "ordinary", "password": USER_PASSWORD},
    )
    assert created.status_code == 201
    user = login(client, "ordinary", USER_PASSWORD)
    headers = authorization(user["access_token"])

    assert client.post(
        "/api/admin/users",
        headers=headers,
        json={"user_id": "blocked", "password": USER_PASSWORD},
    ).status_code == 403
    assert client.get("/api/admin/users", headers=headers).status_code == 403
    assert client.get("/api/auth/me", headers=headers).json()["user_id"] == "ordinary"
    assert client.post("/api/auth/register", json={}).status_code == 404


def test_disabled_user_cannot_login_or_use_existing_access_token(client):
    admin = login(client, "root")
    response = client.post(
        "/api/admin/users",
        headers=authorization(admin["access_token"]),
        json={"user_id": "ordinary", "password": USER_PASSWORD},
    )
    assert response.status_code == 201
    user = login(client, "ordinary", USER_PASSWORD)

    disabled = client.patch(
        "/api/admin/users/status",
        headers=authorization(admin["access_token"]),
        json={"user_id": "ordinary", "is_active": False},
    )
    assert disabled.status_code == 200
    assert disabled.json()["is_active"] is False
    assert client.get(
        "/api/auth/me",
        headers=authorization(user["access_token"]),
    ).status_code == 401
    assert client.post(
        "/api/auth/login",
        json={"user_id": "ordinary", "password": USER_PASSWORD},
    ).status_code == 401


def test_refresh_rotates_token_and_logout_revokes_the_session(client):
    original = login(client, "root")
    refreshed = client.post(
        "/api/auth/refresh",
        json={"refresh_token": original["refresh_token"]},
    )
    assert refreshed.status_code == 200
    current = refreshed.json()
    assert current["refresh_token"] != original["refresh_token"]

    replay = client.post(
        "/api/auth/refresh",
        json={"refresh_token": original["refresh_token"]},
    )
    assert replay.status_code == 401

    claims = jwt.decode(
        current["access_token"],
        options={"verify_signature": False, "verify_exp": False},
        algorithms=["HS256"],
    )
    assert claims["sub"] != "root"
    expired_claims = {**claims, "exp": int(time.time()) - 1}
    expired_access = jwt.encode(
        expired_claims,
        bytes.fromhex("33" * 32),
        algorithm="HS256",
    )
    assert client.get(
        "/api/auth/me",
        headers=authorization(expired_access),
    ).status_code == 401

    assert client.post(
        "/api/auth/logout",
        headers=authorization(current["access_token"]),
    ).status_code == 204
    assert client.get(
        "/api/auth/me",
        headers=authorization(current["access_token"]),
    ).status_code == 401


def test_initial_admin_is_not_overwritten_on_restart(settings):
    with TestClient(create_app(settings)) as first_client:
        assert login(first_client, "root")["user"]["role"] == "admin"

    second_settings = settings.model_copy(
        update={
            "initial_admin_user_id": "replacement",
            "initial_admin_password": SecretStr("ReplacementPassword!234"),
        }
    )
    with TestClient(create_app(second_settings)) as second_client:
        assert login(second_client, "root")["user"]["role"] == "admin"
        rejected = second_client.post(
            "/api/auth/login",
            json={
                "user_id": "replacement",
                "password": "ReplacementPassword!234",
            },
        )
        assert rejected.status_code == 401


def test_validation_errors_do_not_echo_passwords(client):
    admin = login(client, "root")
    secret = "Short1!"
    response = client.post(
        "/api/admin/users",
        headers=authorization(admin["access_token"]),
        json={"user_id": "short", "password": secret},
    )
    assert response.status_code == 422
    assert secret not in response.text


def test_missing_encryption_keys_are_rejected(monkeypatch, tmp_path):
    for name in (
        "USER_ID_ENCRYPTION_KEY",
        "USER_ID_LOOKUP_KEY",
        "JWT_SECRET_KEY",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = Settings(_env_file=None, data_dir=tmp_path)
    with pytest.raises(RuntimeError, match="USER_ID_ENCRYPTION_KEY"):
        with TestClient(create_app(settings)):
            pass
