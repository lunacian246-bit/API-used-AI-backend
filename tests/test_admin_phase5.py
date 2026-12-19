import json

import pytest
from fastapi.testclient import TestClient

from app.admin_storage import JsonAdminStore
from app.main import create_app


ADMIN_PASSWORD = "AdminPassword!234"
USER_PASSWORD = "AUserPassword!234"


def login(client: TestClient, user_id: str = "root", password: str = ADMIN_PASSWORD) -> dict:
    response = client.post(
        "/api/auth/login",
        json={"user_id": user_id, "password": password},
    )
    assert response.status_code == 200
    return response.json()


def test_normal_user_cannot_access_admin_usage(client, settings):
    admin = login(client)
    created = client.post(
        "/api/admin/users",
        headers={"Authorization": f"Bearer {admin['access_token']}"},
        json={"user_id": "ordinary", "password": USER_PASSWORD, "role": "user"},
    )
    assert created.status_code == 201

    user = login(client, "ordinary", USER_PASSWORD)
    headers = {"Authorization": f"Bearer {user['access_token']}"}
    assert client.get("/api/admin/users", headers=headers).status_code == 403
    assert client.get("/api/admin/usage/summary", headers=headers).status_code == 403
    assert client.get("/api/admin/audit", headers=headers).status_code == 403
    assert client.get("/api/usage/me", headers=headers).status_code == 200


def test_admin_edit_role_status_delete_and_audit(client, settings):
    admin = login(client)
    headers = {"Authorization": f"Bearer {admin['access_token']}"}

    created = client.post(
        "/api/admin/users",
        headers=headers,
        json={"user_id": "managed", "password": USER_PASSWORD, "role": "user"},
    )
    assert created.status_code == 201

    edited = client.patch(
        "/api/admin/users",
        headers=headers,
        json={"user_id": "managed", "role": "admin"},
    )
    assert edited.status_code == 200
    assert edited.json()["role"] == "admin"

    disabled = client.patch(
        "/api/admin/users/status",
        headers=headers,
        json={"user_id": "managed", "is_active": False},
    )
    assert disabled.status_code == 200
    assert disabled.json()["is_active"] is False

    deleted = client.request(
        "DELETE",
        "/api/admin/users",
        headers=headers,
        json={"user_id": "managed"},
    )
    assert deleted.status_code == 204

    audit = client.get("/api/admin/audit", headers=headers)
    assert audit.status_code == 200
    actions = [entry["action"] for entry in audit.json()]
    assert "user_create" in actions
    assert "user_role_change" in actions
    assert "user_deactivate" in actions
    assert "user_delete" in actions


def test_last_admin_cannot_be_demoted_or_deleted(client):
    admin = login(client)
    headers = {"Authorization": f"Bearer {admin['access_token']}"}
    demoted = client.patch(
        "/api/admin/users",
        headers=headers,
        json={"user_id": "root", "role": "user"},
    )
    assert demoted.status_code == 409
    deleted = client.request(
        "DELETE",
        "/api/admin/users",
        headers=headers,
        json={"user_id": "root"},
    )
    assert deleted.status_code == 409


def test_usage_aggregation_and_cost(client):
    admin = login(client)
    admin_store: JsonAdminStore = client.app.state.admin_store
    admin_store.record_usage_started("generation-1001", "1" * 64, "gemini-helium")
    admin_store.update_usage("generation-1001", "completed", input_tokens=1_000_000, output_tokens=500_000)

    headers = {"Authorization": f"Bearer {admin['access_token']}"}
    summary = client.get("/api/admin/usage/summary", headers=headers)
    assert summary.status_code == 200
    assert summary.json()["requests"] == 1
    assert summary.json()["input_tokens"] == 1_000_000
    assert summary.json()["output_tokens"] == 500_000
    assert summary.json()["estimated_cost_usd"] == 5.25

    by_model = client.get("/api/admin/usage/by-model", headers=headers)
    assert by_model.status_code == 200
    assert by_model.json()[0]["model"] == "gemini-helium"

    daily = client.get("/api/admin/usage/daily", headers=headers)
    assert daily.status_code == 200
    assert daily.json()[0]["requests"] == 1


def test_admin_store_json_files_are_valid_and_backed_up(settings):
    store = JsonAdminStore(settings.data_dir)
    store.initialize()
    store.record_usage_started("generation-2001", "2" * 64, "gemini-4-carbon")
    raw_usage = json.loads((settings.data_dir / "usage.json").read_text(encoding="utf-8"))
    assert raw_usage["schema_version"] == 1
    assert raw_usage["records"][0]["generation_id"] == "generation-2001"
    assert (settings.data_dir / "usage.json.bak").exists()
