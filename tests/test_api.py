"""
Comprehensive tests for the Sentiment Analysis API.
Tests cover all endpoints, error handling, and edge cases.
"""

import pytest
from fastapi.testclient import TestClient
from src.api import app
from src.model import SentimentAnalyzer


@pytest.fixture
def client():
    """Create a test client for the API."""
    return TestClient(app)


@pytest.fixture
def analyzer():
    """Create a sentiment analyzer instance for testing."""
    return SentimentAnalyzer()


class TestHealthEndpoint:
    """Tests for the /health endpoint."""

    def test_health_check_success(self, client):
        """Test that health check returns successful response."""
        response = client.get("/health")
        assert response.status_code == 200

        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True
        assert "model_info" in data
        assert data["model_info"]["architecture"] == "DistilBERT"

    def test_health_check_model_info(self, client):
        """Test that health check returns correct model information."""
        response = client.get("/health")
        model_info = response.json()["model_info"]

        assert "model_name" in model_info
        assert "device" in model_info
        assert "task" in model_info
        assert model_info["task"] == "Binary Sentiment Classification"


class TestRootEndpoint:
    """Tests for the root endpoint."""

    def test_root_endpoint(self, client):
        """Test that root endpoint returns API information."""
        response = client.get("/")
        assert response.status_code == 200

        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "docs" in data
        assert data["docs"] == "/docs"


class TestAnalyzeEndpoint:
    """Tests for the /analyze endpoint."""

    def test_analyze_positive_text(self, client):
        """Test analyzing clearly positive text."""
        response = client.post(
            "/analyze",
            json={"text": "This product is absolutely amazing! I love it!"}
        )
        assert response.status_code == 200

        data = response.json()
        assert "text" in data
        assert "result" in data
        assert "processing_time_ms" in data

        result = data["result"]
        assert result["sentiment"] == "positive"
        assert result["confidence"] > 0.9
        assert result["label"] == 1
        assert "scores" in result

    def test_analyze_negative_text(self, client):
        """Test analyzing clearly negative text."""
        response = client.post(
            "/analyze",
            json={"text": "Terrible product! Complete waste of money. Very disappointed."}
        )
        assert response.status_code == 200

        data = response.json()
        result = data["result"]
        assert result["sentiment"] == "negative"
        assert result["confidence"] > 0.9
        assert result["label"] == 0

    def test_analyze_neutral_text(self, client):
        """Test analyzing neutral/ambiguous text."""
        response = client.post(
            "/analyze",
            json={"text": "The product is okay. It works as expected."}
        )
        assert response.status_code == 200

        data = response.json()
        result = data["result"]
        # Neutral text should have lower confidence
        assert result["confidence"] < 0.95

    def test_analyze_empty_text(self, client):
        """Test that empty text returns error."""
        response = client.post(
            "/analyze",
            json={"text": ""}
        )
        assert response.status_code == 422  # Validation error

    def test_analyze_whitespace_only(self, client):
        """Test that whitespace-only text returns error."""
        response = client.post(
            "/analyze",
            json={"text": "   "}
        )
        assert response.status_code == 422

    def test_analyze_very_long_text(self, client):
        """Test analyzing very long text (should truncate gracefully)."""
        long_text = "Great product! " * 1000  # Very long text
        response = client.post(
            "/analyze",
            json={"text": long_text}
        )
        assert response.status_code == 200

        data = response.json()
        assert data["result"]["sentiment"] == "positive"

    def test_analyze_special_characters(self, client):
        """Test analyzing text with special characters."""
        response = client.post(
            "/analyze",
            json={"text": "Amazing!!! 🎉🎉🎉 Best purchase ever! 😍"}
        )
        assert response.status_code == 200

        data = response.json()
        assert data["result"]["sentiment"] == "positive"

    def test_analyze_missing_text_field(self, client):
        """Test that missing text field returns error."""
        response = client.post(
            "/analyze",
            json={}
        )
        assert response.status_code == 422

    def test_analyze_response_structure(self, client):
        """Test that response has correct structure."""
        response = client.post(
            "/analyze",
            json={"text": "Good product"}
        )

        data = response.json()

        # Check top-level fields
        assert "text" in data
        assert "result" in data
        assert "processing_time_ms" in data

        # Check result structure
        result = data["result"]
        assert "sentiment" in result
        assert "confidence" in result
        assert "label" in result
        assert "scores" in result

        # Check scores structure
        scores = result["scores"]
        assert "positive" in scores
        assert "negative" in scores

        # Check value types
        assert isinstance(result["confidence"], float)
        assert isinstance(result["label"], int)
        assert isinstance(data["processing_time_ms"], float)


class TestBatchAnalyzeEndpoint:
    """Tests for the /analyze/batch endpoint."""

    def test_batch_analyze_multiple_texts(self, client):
        """Test batch analyzing multiple texts."""
        response = client.post(
            "/analyze/batch",
            json={
                "texts": [
                    "This is amazing!",
                    "Terrible experience.",
                    "It's okay."
                ]
            }
        )
        assert response.status_code == 200

        data = response.json()
        assert "results" in data
        assert "total_processed" in data
        assert "processing_time_ms" in data
        assert "avg_time_per_text_ms" in data

        assert data["total_processed"] == 3
        assert len(data["results"]) == 3

    def test_batch_analyze_results_structure(self, client):
        """Test that batch results have correct structure."""
        response = client.post(
            "/analyze/batch",
            json={
                "texts": ["Great!", "Bad."]
            }
        )

        data = response.json()
        results = data["results"]

        for result in results:
            assert "text" in result
            assert "sentiment" in result
            assert "confidence" in result
            assert "label" in result
            assert "scores" in result

    def test_batch_analyze_sentiments(self, client):
        """Test that batch analysis correctly classifies sentiments."""
        response = client.post(
            "/analyze/batch",
            json={
                "texts": [
                    "Excellent product! Highly recommend!",
                    "Awful quality. Very disappointed."
                ]
            }
        )

        results = response.json()["results"]
        assert results[0]["sentiment"] == "positive"
        assert results[1]["sentiment"] == "negative"

    def test_batch_analyze_empty_list(self, client):
        """Test that empty list returns error."""
        response = client.post(
            "/analyze/batch",
            json={"texts": []}
        )
        assert response.status_code == 422

    def test_batch_analyze_too_many_texts(self, client):
        """Test that exceeding max batch size returns error."""
        response = client.post(
            "/analyze/batch",
            json={"texts": ["text"] * 101}  # Max is 100
        )
        assert response.status_code == 422

    def test_batch_analyze_single_text(self, client):
        """Test batch analysis with single text."""
        response = client.post(
            "/analyze/batch",
            json={"texts": ["Amazing product!"]}
        )
        assert response.status_code == 200

        data = response.json()
        assert data["total_processed"] == 1
        assert len(data["results"]) == 1

    def test_batch_analyze_performance_metrics(self, client):
        """Test that performance metrics are included."""
        response = client.post(
            "/analyze/batch",
            json={
                "texts": ["Text 1", "Text 2", "Text 3"]
            }
        )

        data = response.json()
        assert data["processing_time_ms"] > 0
        assert data["avg_time_per_text_ms"] > 0

        # Average should be total / count
        expected_avg = data["processing_time_ms"] / data["total_processed"]
        assert abs(data["avg_time_per_text_ms"] - expected_avg) < 0.01


class TestSentimentModel:
    """Tests for the sentiment analysis model itself."""

    def test_model_initialization(self, analyzer):
        """Test that model initializes correctly."""
        assert analyzer.model is not None
        assert analyzer.tokenizer is not None
        assert analyzer.device in ["cuda", "mps", "cpu"]

    def test_model_info(self, analyzer):
        """Test model info method."""
        info = analyzer.get_model_info()
        assert "model_name" in info
        assert "device" in info
        assert "architecture" in info
        assert info["architecture"] == "DistilBERT"

    def test_analyze_returns_correct_keys(self, analyzer):
        """Test that analyze returns correct dictionary keys."""
        result = analyzer.analyze("Test text")

        required_keys = {"sentiment", "confidence", "label", "scores"}
        assert set(result.keys()) == required_keys

        assert result["sentiment"] in ["positive", "negative"]
        assert 0 <= result["confidence"] <= 1
        assert result["label"] in [0, 1]

    def test_analyze_confidence_range(self, analyzer):
        """Test that confidence scores are in valid range."""
        texts = [
            "Absolutely amazing!",
            "Terrible!",
            "It's okay."
        ]

        for text in texts:
            result = analyzer.analyze(text)
            assert 0 <= result["confidence"] <= 1
            assert 0 <= result["scores"]["positive"] <= 1
            assert 0 <= result["scores"]["negative"] <= 1

            # Scores should sum to approximately 1
            total = result["scores"]["positive"] + result["scores"]["negative"]
            assert abs(total - 1.0) < 0.001

    def test_analyze_batch_consistency(self, analyzer):
        """Test that batch analysis gives same results as individual."""
        texts = ["Great!", "Bad!"]

        # Individual analysis
        individual_results = [analyzer.analyze(text) for text in texts]

        # Batch analysis
        batch_results = analyzer.analyze_batch(texts)

        # Results should be very similar (allowing for tiny floating point differences)
        for ind, batch in zip(individual_results, batch_results):
            assert ind["sentiment"] == batch["sentiment"]
            assert abs(ind["confidence"] - batch["confidence"]) < 0.001

    def test_analyze_empty_string_error(self, analyzer):
        """Test that empty string raises error."""
        with pytest.raises(ValueError):
            analyzer.analyze("")

    def test_analyze_batch_empty_list_error(self, analyzer):
        """Test that empty list raises error."""
        with pytest.raises(ValueError):
            analyzer.analyze_batch([])

    def test_analyze_batch_with_empty_strings_error(self, analyzer):
        """Test that list of empty strings raises error."""
        with pytest.raises(ValueError):
            analyzer.analyze_batch(["", "  ", ""])


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_analyze_numbers_only(self, client):
        """Test analyzing text with only numbers."""
        response = client.post(
            "/analyze",
            json={"text": "12345 67890"}
        )
        assert response.status_code == 200

    def test_analyze_punctuation_only(self, client):
        """Test analyzing text with only punctuation."""
        response = client.post(
            "/analyze",
            json={"text": "!!!???..."}
        )
        assert response.status_code == 200

    def test_analyze_mixed_language(self, client):
        """Test analyzing text with mixed content."""
        response = client.post(
            "/analyze",
            json={"text": "Great! 很好! Excellent!"}
        )
        assert response.status_code == 200

    def test_analyze_repeated_words(self, client):
        """Test analyzing text with repeated words."""
        response = client.post(
            "/analyze",
            json={"text": "good good good good good"}
        )
        assert response.status_code == 200
        assert response.json()["result"]["sentiment"] == "positive"

    def test_malformed_json(self, client):
        """Test that malformed JSON returns appropriate error."""
        response = client.post(
            "/analyze",
            data="not valid json",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422


class TestCORS:
    """Tests for CORS middleware."""

    def test_cors_headers_present(self, client):
        """Test that CORS headers are present in responses."""
        response = client.get("/health")
        assert "access-control-allow-origin" in response.headers


# Integration tests
class TestIntegration:
    """Integration tests for the full API."""

    def test_full_workflow(self, client):
        """Test a complete workflow: health check, analyze, batch analyze."""
        # 1. Health check
        health = client.get("/health")
        assert health.status_code == 200

        # 2. Single analysis
        single = client.post(
            "/analyze",
            json={"text": "Great product!"}
        )
        assert single.status_code == 200
        assert single.json()["result"]["sentiment"] == "positive"

        # 3. Batch analysis
        batch = client.post(
            "/analyze/batch",
            json={
                "texts": ["Excellent!", "Terrible!", "Okay."]
            }
        )
        assert batch.status_code == 200
        assert batch.json()["total_processed"] == 3

    def test_concurrent_requests(self, client):
        """Test that API handles multiple requests."""
        texts = [
            "Amazing product!",
            "Terrible quality.",
            "It's alright.",
            "Love it!",
            "Hate it."
        ]

        # Make multiple requests
        responses = []
        for text in texts:
            response = client.post("/analyze", json={"text": text})
            responses.append(response)

        # All should succeed
        assert all(r.status_code == 200 for r in responses)
