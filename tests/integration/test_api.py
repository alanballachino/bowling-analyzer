"""Integration tests for the REST API."""

import pytest
from fastapi.testclient import TestClient

from bowling_analyzer.api.app import create_app


@pytest.fixture
def client():
    """Create test client."""
    app = create_app()
    return TestClient(app)


class TestHealthEndpoints:
    """Tests for health check endpoints."""

    def test_health_check(self, client):
        """Test health endpoint."""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "timestamp" in data

    def test_root_endpoint(self, client):
        """Test root endpoint."""
        response = client.get("/")

        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Bowling Shot Analyzer API"
        assert "version" in data


class TestAnalysisEndpoints:
    """Tests for analysis endpoints."""

    def test_analyze_no_file(self, client):
        """Test analyze endpoint without file."""
        response = client.post("/api/v1/analyze")

        assert response.status_code == 422  # Validation error

    def test_analyze_invalid_format(self, client, temp_dir):
        """Test analyze with unsupported format."""
        # Create a text file
        test_file = temp_dir / "test.txt"
        test_file.write_text("not a video")

        with open(test_file, "rb") as f:
            response = client.post(
                "/api/v1/analyze",
                files={"video": ("test.txt", f, "text/plain")},
            )

        assert response.status_code == 400
        assert "Unsupported format" in response.json()["detail"]

    def test_get_status_not_found(self, client):
        """Test getting status for nonexistent analysis."""
        response = client.get("/api/v1/status/nonexistent-id")

        assert response.status_code == 404

    def test_get_results_not_found(self, client):
        """Test getting results for nonexistent analysis."""
        response = client.get("/api/v1/results/nonexistent-id")

        assert response.status_code == 404

    def test_list_analyses(self, client):
        """Test listing analyses."""
        response = client.get("/api/v1/analyses")

        assert response.status_code == 200
        data = response.json()
        assert "analyses" in data
        assert "total" in data
        assert "page" in data
        assert "page_size" in data

    def test_delete_not_found(self, client):
        """Test deleting nonexistent analysis."""
        response = client.delete("/api/v1/results/nonexistent-id")

        assert response.status_code == 404


class TestOpenAPISchema:
    """Tests for OpenAPI documentation."""

    def test_openapi_json(self, client):
        """Test OpenAPI schema is available."""
        response = client.get("/openapi.json")

        assert response.status_code == 200
        data = response.json()
        assert "openapi" in data
        assert "info" in data
        assert "paths" in data

    def test_docs_endpoint(self, client):
        """Test docs endpoint is available."""
        response = client.get("/docs")

        assert response.status_code == 200
