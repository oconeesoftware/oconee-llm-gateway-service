from fastapi.testclient import TestClient


def test_health_reports_ok_and_configured_providers(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["providers"] == {"openai": False, "anthropic": False, "fake": True}
