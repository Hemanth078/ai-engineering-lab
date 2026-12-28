"""Shared pytest fixtures for AI Engineering Lab backend tests."""

import os
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def test_env_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        os.environ["DATABASE_URL"] = f"sqlite:///{tmp / 'test_ai_lab.db'}"
        os.environ["UPLOAD_DIR"] = str(tmp / "uploads")
        os.environ["SENTINEL_MODEL_DIR"] = str(tmp / "sentinel_models")
        os.environ["SECRET_KEY"] = "pytest-secret-key-at-least-32-characters-long"
        os.environ["LLM_PROVIDER"] = "deterministic_demo"
        os.environ["EMBEDDING_BACKEND"] = "hash_dense_384"

        from app.core.config import get_settings
        get_settings.cache_clear()
        yield tmp


@pytest.fixture()
def client(test_env_dir):
    from app.database.session import Base, engine, init_db
    from app.main import app

    Base.metadata.drop_all(bind=engine)
    init_db()
    with TestClient(app) as tc:
        yield tc


def register_and_get_headers(client: TestClient, username: str, email: str, role: str = "engineer") -> dict:
    resp = client.post(
        "/api/auth/register",
        json={
            "email": email,
            "username": username,
            "password": "StrongPassword123!",
            "role": role,
        },
    )
    assert resp.status_code == 201, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
