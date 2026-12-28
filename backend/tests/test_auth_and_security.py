"""Automated tests for authentication, RBAC, upload safety, and path traversal."""

from app.core.security import safe_resolve_path, sanitize_filename
from app.core.config import Settings
from fastapi import HTTPException
import pytest
import json
import os
import subprocess
import sys
from pathlib import Path
from fastapi.testclient import TestClient

from tests.conftest import register_and_get_headers


def test_register_login_and_me(client):
    headers = register_and_get_headers(client, "alice_ml", "alice@example.com", role="engineer")
    me = client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["username"] == "alice_ml"
    assert me.json()["role"] == "engineer"

    login = client.post(
        "/api/auth/login",
        json={"username_or_email": "alice_ml", "password": "StrongPassword123!"},
    )
    assert login.status_code == 200
    assert "access_token" in login.json()

    bad_login = client.post(
        "/api/auth/login",
        json={"username_or_email": "alice_ml", "password": "WrongPassword!"},
    )
    assert bad_login.status_code == 401


def test_relative_sqlite_database_path_is_anchored_to_backend_directory():
    settings = Settings(DATABASE_URL="sqlite:///./ai_lab.db")
    database_path = settings.DATABASE_URL.removeprefix("sqlite:///")

    assert Path(database_path).is_absolute()
    assert Path(database_path).name == "ai_lab.db"
    assert Path(database_path).parent.name == "backend"


def test_registered_user_persists_across_backend_restart(test_env_dir):
    from app.database.session import Base, engine, init_db
    from app.main import app

    Base.metadata.drop_all(bind=engine)
    init_db()

    with TestClient(app) as first_process:
        registered = first_process.post(
            "/api/auth/register",
            json={
                "email": "Persistent.User@Example.COM",
                "username": "persistent_user",
                "password": "StrongPassword123!",
                "role": "engineer",
            },
        )
        assert registered.status_code == 201

    with TestClient(app) as restarted_process:
        login = restarted_process.post(
            "/api/auth/login",
            json={
                "username_or_email": "persistent.user@example.com",
                "password": "StrongPassword123!",
            },
        )
        assert login.status_code == 200
        assert login.json()["user"]["username"] == "persistent_user"

        bad_login = restarted_process.post(
            "/api/auth/login",
            json={
                "username_or_email": "persistent.user@example.com",
                "password": "IncorrectPassword!",
            },
        )
        assert bad_login.status_code == 401


def test_registered_user_persists_across_reload_from_different_working_directories(tmp_path):
    backend_dir = Path(__file__).resolve().parents[1]
    repository_dir = backend_dir.parent
    database_path = tmp_path / "reload_ai_lab.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    script = (
        "import json; "
        "from fastapi.testclient import TestClient; "
        "from app.core.config import get_settings; "
        "from app.database.session import init_db; "
        "from app.main import app; "
        "init_db(); "
        "client = TestClient(app); "
        "response = client.post('/api/auth/register', json={"
        "'email':'Reload.User@Example.COM',"
        "'username':'reload_user',"
        "'password':'StrongPassword123!',"
        "'role':'engineer'}); "
        "print(json.dumps({'status': response.status_code, "
        "'database_url': get_settings().DATABASE_URL}))"
    )
    login_script = (
        "import json; "
        "from fastapi.testclient import TestClient; "
        "from app.core.config import get_settings; "
        "from app.database.session import init_db; "
        "from app.main import app; "
        "init_db(); "
        "client = TestClient(app); "
        "response = client.post('/api/auth/login', json={"
        "'username_or_email':'reload.user@example.com',"
        "'password':'StrongPassword123!'}); "
        "bad_response = client.post('/api/auth/login', json={"
        "'username_or_email':'reload.user@example.com',"
        "'password':'IncorrectPassword!'}); "
        "print(json.dumps({'status': response.status_code, "
        "'bad_status': bad_response.status_code, "
        "'username': response.json().get('user', {}).get('username'), "
        "'database_url': get_settings().DATABASE_URL}))"
    )

    environment = os.environ.copy()
    environment["DATABASE_URL"] = database_url
    environment["PYTHONPATH"] = str(backend_dir)
    environment["LLM_PROVIDER"] = "deterministic_demo"

    first = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repository_dir,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    restarted = subprocess.run(
        [sys.executable, "-c", login_script],
        cwd=backend_dir,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )

    first_result = json.loads(first.stdout.strip().splitlines()[-1])
    restarted_result = json.loads(restarted.stdout.strip().splitlines()[-1])

    assert first_result["status"] == 201
    assert restarted_result["status"] == 200
    assert restarted_result["bad_status"] == 401
    assert restarted_result["username"] == "reload_user"
    assert first_result["database_url"] == database_url
    assert restarted_result["database_url"] == database_url


def test_unauthenticated_access_rejected(client):
    assert client.get("/api/dashboard/summary").status_code == 401
    assert client.get("/api/trustlens/documents").status_code == 401
    assert client.get("/api/cortex/tasks").status_code == 401
    assert client.get("/api/sentinel/incidents").status_code == 401


def test_path_traversal_and_filename_sanitization(tmp_path: Path):
    cleaned = sanitize_filename("../../etc/passwd")
    assert ".." not in cleaned
    assert "/" not in cleaned

    with pytest.raises(HTTPException):
        safe_resolve_path(tmp_path, "../../outside.txt")


def test_document_authorization_and_upload_validation(client):
    alice_headers = register_and_get_headers(client, "alice_doc", "alice_doc@example.com")
    bob_headers = register_and_get_headers(client, "bob_doc", "bob_doc@example.com")

    # Reject unsupported file extension
    bad_upload = client.post(
        "/api/trustlens/documents/upload",
        headers=alice_headers,
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_upload.status_code == 400

    # Alice uploads a valid markdown document
    good_upload = client.post(
        "/api/trustlens/documents/upload",
        headers=alice_headers,
        files={"file": ("notes.md", b"# Secret Architecture\nAlice private design doc.", "text/markdown")},
    )
    assert good_upload.status_code == 201
    doc_id = good_upload.json()["id"]

    # Bob cannot access or delete Alice's document
    assert client.get(f"/api/trustlens/documents/{doc_id}", headers=bob_headers).status_code == 403
    assert client.delete(f"/api/trustlens/documents/{doc_id}", headers=bob_headers).status_code == 403
