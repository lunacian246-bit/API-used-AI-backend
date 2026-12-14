import json
import pytest
from pydantic import ValidationError

from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.main import create_app
from app.settings import Settings


def test_cors_origins_support_multiple_trusted_domains(tmp_path):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        user_id_encryption_key=SecretStr("11" * 32),
        user_id_lookup_key=SecretStr("22" * 32),
        jwt_secret_key=SecretStr("33" * 32),
        cors_origins="https://app.example.com, https://preview.example.com/",
    )
    assert settings.allowed_frontend_origins() == [
        "https://app.example.com",
        "https://preview.example.com",
    ]
    with TestClient(create_app(settings)) as client:
        response = client.options(
            "/api/auth/login",
            headers={
                "Origin": "https://preview.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == "https://preview.example.com"


def test_storage_dir_alias(monkeypatch, tmp_path):
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path))
    settings = Settings(
        _env_file=None,
        user_id_encryption_key=SecretStr("11" * 32),
        user_id_lookup_key=SecretStr("22" * 32),
        jwt_secret_key=SecretStr("33" * 32),
    )
    assert settings.data_dir == tmp_path


def test_production_rejects_http_cors(tmp_path):
    with pytest.raises(ValidationError, match="Production CORS origins must use HTTPS"):
        Settings(
            _env_file=None,
            environment="production",
            data_dir=tmp_path,
            frontend_url="http://localhost:3000",
            user_id_encryption_key=SecretStr("11" * 32),
            user_id_lookup_key=SecretStr("22" * 32),
            jwt_secret_key=SecretStr("33" * 32),
        )


def test_json_storage_survives_app_restart(tmp_path):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        user_id_encryption_key=SecretStr("11" * 32),
        user_id_lookup_key=SecretStr("22" * 32),
        jwt_secret_key=SecretStr("33" * 32),
        initial_admin_user_id="root",
        initial_admin_password=SecretStr("AdminPassword!234"),
    )

    with TestClient(create_app(settings)) as first:
        login = first.post(
            "/api/auth/login",
            json={"user_id": "root", "password": "AdminPassword!234"},
        )
        assert login.status_code == 200

    assert (tmp_path / "users.json").exists()
    assert (tmp_path / "usage.json").exists()
    assert (tmp_path / "audit.json").exists()

    first_payload = json.loads((tmp_path / "users.json").read_text(encoding="utf-8"))
    assert first_payload["initial_admin_created"] is True
    assert len(first_payload["users"]) == 1
    assert "sessions" not in first_payload
    first_sessions = json.loads((tmp_path / "sessions.json").read_text(encoding="utf-8"))
    assert len(first_sessions["sessions"]) == 1

    with TestClient(create_app(settings)) as second:
        login = second.post(
            "/api/auth/login",
            json={"user_id": "root", "password": "AdminPassword!234"},
        )
        assert login.status_code == 200

    second_payload = json.loads((tmp_path / "users.json").read_text(encoding="utf-8"))
    assert second_payload["users"] == first_payload["users"]
    assert "sessions" not in second_payload


def test_legacy_sessions_are_migrated_out_of_users_json(tmp_path):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        user_id_encryption_key=SecretStr("11" * 32),
        user_id_lookup_key=SecretStr("22" * 32),
        jwt_secret_key=SecretStr("33" * 32),
        initial_admin_user_id="root",
        initial_admin_password=SecretStr("AdminPassword!234"),
    )
    with TestClient(create_app(settings)) as client:
        login = client.post(
            "/api/auth/login",
            json={"user_id": "root", "password": "AdminPassword!234"},
        )
        assert login.status_code == 200

    users_path = tmp_path / "users.json"
    users_payload = json.loads(users_path.read_text(encoding="utf-8"))
    sessions_payload = json.loads((tmp_path / "sessions.json").read_text(encoding="utf-8"))
    users_payload["sessions"] = sessions_payload["sessions"]
    users_path.write_text(json.dumps(users_payload), encoding="utf-8")
    (tmp_path / "sessions.json").unlink()

    with TestClient(create_app(settings)) as client:
        assert "sessions" not in json.loads(users_path.read_text(encoding="utf-8"))
        me = client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {login.json()['access_token']}"},
        )
        assert me.status_code == 200
        migrated_sessions = json.loads((tmp_path / "sessions.json").read_text(encoding="utf-8"))
        assert len(migrated_sessions["sessions"]) == 1
