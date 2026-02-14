import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, ANY
import numpy as np
import sys
import os
import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.main import app

client = TestClient(app)

def test_tfs_uninitialized_error(mock_recsys_container):
    """Verify 500 error if retrieval stub is missing in container."""
    mock_recsys_container.retrieval_stub = None
    response = client.get("/recommend/user_1")
    assert response.status_code == 500
    assert "TFS connection error" in response.json()["detail"]

def test_grpc_timeout_error(mock_recsys_container):
    """Simulate gRPC timeout via predict_embedding."""
    mock_recsys_container.fetch_user_profile.return_value = (str([0.1]*384), 25, 'm', 'US', 1, 'T', 'f', 'p')
    mock_recsys_container.predict_user_embedding.side_effect = Exception("RPC Deadline Exceeded")

    response = client.get("/recommend/user_1")
    assert response.status_code == 500

def test_empty_outputs_error(mock_recsys_container):
    """Simulate TFS returning an empty output map."""
    mock_recsys_container.fetch_user_profile.return_value = (str([0.1]*384), 25, 'm', 'US', 1, 'T', 'f', 'p')
    mock_recsys_container.predict_user_embedding.side_effect = RuntimeError("TFS returned empty outputs")

    response = client.get("/recommend/user_1")
    assert response.status_code == 500
    assert "TFS returned empty outputs" in response.json()["detail"]

def test_ranking_empty_response_fallback(mock_recsys_container):
    """Verify that if ranking fails/returns original candidates, we still get results."""
    mock_recsys_container.fetch_user_profile.return_value = (str([0.1]*384), 25, 'm', 'US', 1, 'T', 'f', 'p')
    now = datetime.datetime.now()
    candidates = [("i1", "T1", "C1", now, "en", str([0.1]*384), 0.9)]
    mock_recsys_container.search_items.return_value = candidates
    
    # rank_candidates refactored to return candidates on failure/empty
    mock_recsys_container.rank_candidates.return_value = [{"item_id": "i1", "title": "T1", "category": "C1", "score": 0.9, "publish_date": "None"}]
    
    response = client.get("/recommend/user_1")
    assert response.status_code == 200
    data = response.json()
    assert any(item["item_id"] == "i1" for item in data)

def test_redis_get_failure_non_blocking(mock_recsys_container):
    """Verify that a Redis read failure doesn't crash the recommendation."""
    mock_redis = MagicMock()
    mock_redis.get.side_effect = Exception("Redis Down")
    mock_recsys_container.redis_client = mock_redis
    
    # Proceed to DB fallback (profile not found)
    mock_recsys_container.fetch_user_profile.return_value = None
    mock_recsys_container.get_trending_items.return_value = [{"item_id": "trend", "title": "T", "category": "C", "score": 1.0}]
    
    response = client.get("/recommend/new_user")
    assert response.status_code == 200
    assert response.json()[0]["item_id"] == "trend"
