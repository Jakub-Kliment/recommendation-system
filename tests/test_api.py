import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock
import numpy as np
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_recommend_success(mock_recsys_container):
    # Setup mocks via the fixture
    mock_recsys_container.fetch_user_profile.return_value = (str([0.1]*384), 25, 'male', 'US', 10, 'Tech', 'free', 'phone')
    mock_recsys_container.fetch_user_history.return_value = [""] * 10
    mock_recsys_container.search_items.return_value = [("i1", "Title 1", "Tech", None, "en", str([0.1]*384), 0.9)]
    mock_recsys_container.predict_user_embedding.return_value = [0.1] * 128
    mock_recsys_container.rank_candidates.return_value = [{"item_id": "i1", "title": "Title 1", "category": "Tech", "score": 0.9, "publish_date": "None"}]
    
    response = client.get("/recommend/user_123")
    
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["item_id"] == "i1"

def test_track_interaction(mock_recsys_container):
    payload = {
        "user_id": "u1",
        "item_id": "i1",
        "interaction_type": "click",
        "duration": 10
    }
    response = client.post("/track", json=payload)
    assert response.status_code == 200
    assert response.json() == {"status": "captured"}
    assert mock_recsys_container.save_interaction.called

def test_recommend_model_not_loaded(mock_recsys_container):
    # Simulate retrieval stub missing in container
    mock_recsys_container.retrieval_stub = None
    response = client.get("/recommend/user_123")
    assert response.status_code == 500
    assert "TFS connection error" in response.json()["detail"]
