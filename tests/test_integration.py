import pytest
from fastapi.testclient import TestClient
import numpy as np
from unittest.mock import MagicMock, patch
import sys
import os

# Ensure app is in path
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
    # It must return a Tensor shape (1, 128)
    # We want it to return [1.0, 0.0, ... 0.0] to match Item 1
    mock_model = MagicMock()
    mock_output = MagicMock()
    
    # Create the vector
    vec = np.zeros((1, 128), dtype=np.float32)
    vec[0, 0] = 1.0
    
    mock_output.numpy.return_value = vec
    mock_model.return_value = mock_output
    
    # Patch the global user_model in app.main
    with patch("app.main.user_model", mock_model):
        response = client.get("/recommend/user_9999")
        
    assert response.status_code == 200
    data = response.json()
    
    # Expect at least the target item
    assert len(data) >= 1
    
    # Check top result
    top_item = data[0]
    assert top_item["item_id"] == "item_9991"
    assert top_item["title"] == "Integration Target"
    
    # The score should be close to 1.0 (Cosine similarity of identical vectors)
    # 1 - distance. Distance for identical = 0. So score ~ 1.
    assert top_item["score"] > 0.99
    
    # If the noise item is present, it should have a lower score
    if len(data) > 1:
        # Check if item 'item_9992' is in there
        noise_item = next((i for i in data if i["item_id"] == "item_9992"), None)
        if noise_item:
            assert noise_item["score"] < top_item["score"]
