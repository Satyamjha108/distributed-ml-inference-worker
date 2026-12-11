import time

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_submit_and_poll_job_lifecycle() -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    resp = client.post("/jobs", json={"features": [0.25] * 16, "priority": 5})
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    status_body = {}
    for _ in range(25):
        poll = client.get(f"/jobs/{job_id}")
        assert poll.status_code == 200
        status_body = poll.json()
        if status_body["status"] == "completed":
            break
        time.sleep(0.02)

    assert status_body["status"] == "completed"
    assert "predicted_class" in status_body["result"]
