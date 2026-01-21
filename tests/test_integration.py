import pytest
from fastapi.testclient import TestClient
import numpy as np
from unittest.mock import MagicMock, patch
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.main import app

client = TestClient(app)

def test_full_recommendation_flow(seed_data):
    """
    Integration test:
    1. Request recommendation for Test User (9999).
    2. App fetches user from Real DB.
    3. App calls User Model (Mocked to return specific vector).
    4. App searches Items in Real DB using vector.
    5. Returns items sorted by similarity.
    """
    
    # Mock the user_model
    mock_model = MagicMock()
    mock_output = MagicMock()
    
    vec = np.zeros((1, 128), dtype=np.float32)
    vec[0, 0] = 1.0
    
    mock_output.numpy.return_value = vec
    mock_model.return_value = mock_output
    
    with patch("app.main.user_model", mock_model):
        response = client.get("/recommend/user_9999")
        
    assert response.status_code == 200
    data = response.json()
    
    item_ids = [item["item_id"] for item in data]
    assert "item_9991" not in item_ids
    
    assert len(data) > 0
    assert any(item["item_id"] == "item_9992" for item in data)
