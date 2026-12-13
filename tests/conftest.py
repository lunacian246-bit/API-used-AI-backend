import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.main import create_app
from app.settings import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        app_name="Test API",
        frontend_url="http://localhost:3000",
        environment="test",
        data_dir=tmp_path,
        user_id_encryption_key=SecretStr("11" * 32),
        user_id_lookup_key=SecretStr("22" * 32),
        jwt_secret_key=SecretStr("33" * 32),
        initial_admin_user_id="root",
        initial_admin_password=SecretStr("AdminPassword!234"),
    )


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as test_client:
        yield test_client
