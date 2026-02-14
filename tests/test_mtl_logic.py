import pytest
import numpy as np
import tensorflow as tf
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.main import app

client = TestClient(app)

def test_api_utility_score_calculation(mock_recsys_container):
    """
    Test that the API correctly combines multiple model outputs into a utility score.
    """
    mock_recsys_container.fetch_user_profile.return_value = (str([0.1]*384), 25, 'm', 'US', 1, 'T', 'f', 'p')
    mock_recsys_container.fetch_user_history.return_value = []
    mock_recsys_container.search_items.return_value = [("i1", "T", "C", None, "en", str([0.1]*384), 0.9)]
    mock_recsys_container.predict_user_embedding.return_value = [0.1]*128
    
    # Mock ranker result with a specific score
    mock_recsys_container.rank_candidates.return_value = [{"item_id": "i1", "title": "T", "category": "C", "score": 0.5, "publish_date": "None"}]

    response = client.get("/recommend/user_123")
    assert response.status_code == 200
    # Recency boost adds 20% by default if publish_date is missing/now
    # 0.5 * 1.2 = 0.6
    assert response.json()[0]["score"] == pytest.approx(0.6)
