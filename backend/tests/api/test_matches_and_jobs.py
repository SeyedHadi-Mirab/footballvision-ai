from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from footballvision.api.main import create_app
from footballvision.config import AppConfig

VALID_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\0" * 64


def make_client(tmp_path: Path, max_upload_bytes: int = 1024 * 1024) -> TestClient:
    app = create_app(
        config=AppConfig(
            max_upload_bytes=max_upload_bytes,
            local_storage_root=tmp_path / "uploads",
            database_path=tmp_path / "footballvision.sqlite3",
            analysis_root=tmp_path / "analysis",
        )
    )
    return TestClient(app)


def upload_match(client: TestClient) -> dict[str, object]:
    response = client.post(
        "/api/v1/matches",
        data={"title": "Quarter-final"},
        files={"file": ("match.mp4", BytesIO(VALID_MP4), "video/mp4")},
    )
    assert response.status_code == 201
    return response.json()


def test_valid_upload_creates_match_and_stores_original(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    match = upload_match(client)

    assert match["title"] == "Quarter-final"
    assert match["media_format"] == "mp4"
    assert match["size_bytes"] == len(VALID_MP4)

    get_response = client.get(f"/api/v1/matches/{match['id']}")
    assert get_response.status_code == 200

    storage_files = list((tmp_path / "uploads").rglob("original-*"))
    assert len(storage_files) == 1
    assert storage_files[0].read_bytes() == VALID_MP4


def test_match_and_job_metadata_survive_api_restart(tmp_path: Path) -> None:
    settings = AppConfig(
        local_storage_root=tmp_path / "uploads",
        database_path=tmp_path / "footballvision.sqlite3",
        analysis_root=tmp_path / "analysis",
    )
    first = TestClient(create_app(config=settings))
    match = upload_match(first)
    job = first.post(
        f"/api/v1/matches/{match['id']}/analysis-runs",
        json={"configuration": {"mode": "crop", "image_size": 1280}},
    ).json()

    restarted = TestClient(create_app(config=settings))
    assert restarted.get(f"/api/v1/matches/{match['id']}").json()["id"] == match["id"]
    assert restarted.get(f"/api/v1/analysis-runs/{job['id']}").json()["id"] == job["id"]
    assert restarted.get(f"/api/v1/matches/{match['id']}/analysis-runs").json()["total"] == 1
    original = restarted.get(f"/api/v1/matches/{match['id']}/video")
    assert original.status_code == 200
    assert original.content == VALID_MP4


def test_artifact_endpoint_uses_persisted_safe_path(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    match = upload_match(client)
    job = client.post(f"/api/v1/matches/{match['id']}/analysis-runs", json={}).json()
    artifact_path = tmp_path / "analysis" / "sample" / "tracking.jsonl"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_text('{"type":"summary"}\n', encoding="utf-8")
    stored = client.app.state.jobs.get(job["id"])
    stored.artifacts = {"tracking": "sample/tracking.jsonl"}
    client.app.state.jobs.update(stored)

    response = client.get(f"/api/v1/analysis-runs/{job['id']}/artifacts/tracking")
    assert response.status_code == 200
    assert response.text.replace("\r\n", "\n") == '{"type":"summary"}\n'


def test_annotated_video_prefers_browser_conversion_and_preserves_source(
    tmp_path: Path,
) -> None:
    client = make_client(tmp_path)
    match = upload_match(client)
    job = client.post(f"/api/v1/matches/{match['id']}/analysis-runs", json={}).json()
    source_path = tmp_path / "analysis" / "sample" / "annotated.mp4"
    browser_path = source_path.with_name("annotated.browser.mp4")
    source_path.parent.mkdir(parents=True)
    source_bytes = b"original-mpeg4-result"
    browser_bytes = b"converted-h264-result"
    source_path.write_bytes(source_bytes)
    browser_path.write_bytes(browser_bytes)
    stored = client.app.state.jobs.get(job["id"])
    stored.artifacts = {"annotated_video": "sample/annotated.mp4"}
    client.app.state.jobs.update(stored)

    response = client.get(
        f"/api/v1/analysis-runs/{job['id']}/artifacts/annotated_video",
        headers={"Range": "bytes=0-7"},
    )

    assert response.status_code == 206
    assert response.headers["content-type"] == "video/mp4"
    assert response.headers["accept-ranges"] == "bytes"
    assert response.headers["content-range"] == f"bytes 0-7/{len(browser_bytes)}"
    assert response.content == browser_bytes[:8]
    assert source_path.read_bytes() == source_bytes


def test_upload_rejects_supported_extension_with_malformed_media(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    response = client.post(
        "/api/v1/matches",
        files={"file": ("match.mp4", BytesIO(b"not a video"), "video/mp4")},
    )

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "malformed_media"


def test_upload_rejects_unsupported_format(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    response = client.post(
        "/api/v1/matches",
        files={"file": ("match.txt", BytesIO(b"text"), "text/plain")},
    )

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "unsupported_format"


def test_upload_rejects_size_over_limit(tmp_path: Path) -> None:
    client = make_client(tmp_path, max_upload_bytes=32)
    response = client.post(
        "/api/v1/matches",
        files={"file": ("match.mp4", BytesIO(VALID_MP4), "video/mp4")},
    )

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "upload_too_large"


def test_job_status_retry_cancel_and_idempotency(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    match = upload_match(client)

    create_response = client.post(
        f"/api/v1/matches/{match['id']}/analysis-runs",
        json={
            "run_id": "run-123",
            "configuration": {"model_version": "yolo-v1", "device": "cpu"},
        },
    )
    assert create_response.status_code == 202
    job = create_response.json()
    assert job["status"] == "queued"
    assert job["configuration"] == {"model_version": "yolo-v1", "device": "cpu"}

    repeated = client.post(
        f"/api/v1/matches/{match['id']}/analysis-runs",
        json={"run_id": "run-123", "configuration": {"device": "cuda"}},
    )
    assert repeated.status_code == 202
    assert repeated.json()["id"] == job["id"]
    assert repeated.json()["configuration"] == {
        "model_version": "yolo-v1",
        "device": "cpu",
    }

    status = client.get(f"/api/v1/analysis-runs/{job['id']}")
    assert status.status_code == 200
    assert status.json()["status"] == "queued"

    cancelled = client.post(f"/api/v1/analysis-runs/{job['id']}/cancel")
    assert cancelled.status_code == 202
    assert cancelled.json()["status"] == "cancelled"

    retried = client.post(f"/api/v1/analysis-runs/{job['id']}/retry")
    assert retried.status_code == 202
    assert retried.json()["status"] == "queued"
    assert retried.json()["attempt"] == 2


def test_job_failure_and_retry(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    match = upload_match(client)
    job = client.post(
        f"/api/v1/matches/{match['id']}/analysis-runs",
        json={"configuration": {"device": "cpu"}},
    ).json()

    service = client.app.state.job_service
    service.start(job["id"])
    service.fail(job["id"], "worker_error", "The worker could not process the video")

    failed = client.get(f"/api/v1/analysis-runs/{job['id']}").json()
    assert failed["status"] == "failed"
    assert failed["error"]["code"] == "worker_error"
    assert failed["error"]["retryable"] is True

    retried = client.post(f"/api/v1/analysis-runs/{job['id']}/retry")
    assert retried.status_code == 202
    assert retried.json()["status"] == "queued"


def test_missing_match_or_job_returns_explicit_error(tmp_path: Path) -> None:
    client = make_client(tmp_path)

    missing_match = client.post(
        "/api/v1/matches/does-not-exist/analysis-runs",
        json={"configuration": {}},
    )
    assert missing_match.status_code == 404
    assert "not found" in missing_match.json()["detail"]

    missing_job = client.get("/api/v1/analysis-runs/does-not-exist")
    assert missing_job.status_code == 404


def test_run_id_is_idempotent_only_for_the_same_match(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    first_match = upload_match(client)
    second_match = upload_match(client)

    first = client.post(
        f"/api/v1/matches/{first_match['id']}/analysis-runs",
        json={"run_id": "shared-run", "configuration": {"device": "cpu"}},
    )
    assert first.status_code == 202

    conflict = client.post(
        f"/api/v1/matches/{second_match['id']}/analysis-runs",
        json={"run_id": "shared-run", "configuration": {"device": "cpu"}},
    )
    assert conflict.status_code == 409


def test_quicktime_mov_container_signature_is_accepted(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    mov = b"\x00\x00\x00\x14mdat" + b"\0" * 64
    response = client.post(
        "/api/v1/matches",
        files={"file": ("match.mov", BytesIO(mov), "video/quicktime")},
    )

    assert response.status_code == 201
