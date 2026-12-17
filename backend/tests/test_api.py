"""Phase 1 FastAPI endpoint and middleware tests."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "Enterprise AI Company Policy Assistant"
    assert data["version"] == "0.1.0"
    assert "timestamp" in data
    assert data["uptime_seconds"] >= 0
    assert "x-request-id" in response.headers


def test_system_info_endpoint_exposes_only_safe_diagnostics():
    response = client.get("/api/system/info")
    assert response.status_code == 200
    data = response.json()
    assert data["backend_port"] == 8000
    assert "http://localhost:5173" in data["cors_allowed_origins"]
    assert data["ai_capabilities"]["embeddings"] == "upcoming_phase_2"
    assert data["ai_capabilities"]["rag_pipeline"] == "upcoming_phase_4"
    assert data["feature_flags"]["ai_assistant_enabled"] is False
    # Ensure no sensitive environment dump keys are leaked
    serialized = str(data).lower()
    assert "secret" not in serialized
    assert "password" not in serialized
    assert "api_key" not in serialized


def test_cors_allows_configured_origin_and_blocks_unknown_origin():
    allowed = client.options(
        "/api/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"

    blocked = client.options(
        "/api/health",
        headers={
            "Origin": "https://untrusted-site.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert "access-control-allow-origin" not in blocked.headers


def test_structured_error_handling_for_missing_policy():
    response = client.get("/api/policies/POL-DOES-NOT-EXIST")
    assert response.status_code == 404
    data = response.json()
    assert data["status"] == "error"
    assert data["error"]["code"] == "RESOURCE_NOT_FOUND"
    assert "request_id" in data["error"]
    assert "timestamp" in data["error"]


def test_swagger_docs_and_openapi_available():
    docs = client.get("/docs")
    assert docs.status_code == 200
    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    paths = openapi.json()["paths"]
    assert "/api/health" in paths
    assert "/api/system/info" in paths
    assert "/api/policies" in paths
    assert "/api/evaluation/questions" in paths


def test_policies_endpoints_return_synthetic_nexora_dataset():
    listing = client.get("/api/policies")
    assert listing.status_code == 200
    data = listing.json()
    assert data["company_name"] == "Nexora Technologies"
    assert data["total_policies"] == 8
    assert all(p["pdf_exists"] is True for p in data["policies"])

    detail = client.get("/api/policies/POL-HR-001")
    assert detail.status_code == 200
    detail_data = detail.json()
    assert detail_data["policy_id"] == "POL-HR-001"
    assert "Employee Leave Policy" in detail_data["content_markdown"]


def test_evaluation_questions_endpoint_has_no_fabricated_results():
    response = client.get("/api/evaluation/questions")
    assert response.status_code == 200
    data = response.json()
    assert data["total_questions"] == 36
    assert data["evaluation_executed"] is False
    assert data["evaluation_status"] == "upcoming_phase_5"
    assert data["category_counts"]["answerable"] == 24
    assert data["category_counts"]["unanswerable"] == 6
    assert data["category_counts"]["ambiguous"] == 6

