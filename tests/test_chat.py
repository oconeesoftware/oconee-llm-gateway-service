from fastapi.testclient import TestClient


def test_chat_returns_completion_from_fake_provider(client: TestClient) -> None:
    response = client.post(
        "/v1/chat",
        json={"messages": [{"role": "user", "content": "Hello gateway"}]},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == "fake"
    assert body["model"] == "fake-1"
    assert "Hello gateway" in body["content"]
    assert body["usage"]["input_tokens"] > 0
    assert body["usage"]["output_tokens"] > 0
    assert body["latency_ms"] >= 0


def test_chat_rejects_empty_message_list(client: TestClient) -> None:
    response = client.post("/v1/chat", json={"messages": []})

    assert response.status_code == 422


def test_chat_rejects_out_of_range_temperature(client: TestClient) -> None:
    response = client.post(
        "/v1/chat",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "temperature": 3.0,
        },
    )

    assert response.status_code == 422
