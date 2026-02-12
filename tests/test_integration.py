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
    
    # Mock the gRPC stubs
    mock_retrieval_stub = MagicMock()
    import tensorflow as tf
    vec = np.zeros((1, 128), dtype=np.float32)
    vec[0, 0] = 1.0
    
    mock_ret_res = MagicMock()
    mock_ret_res.outputs = {"output_0": tf.make_tensor_proto(vec)}
    mock_retrieval_stub.Predict.return_value = mock_ret_res

    mock_ranking_stub = MagicMock()
    mock_rank_res = MagicMock()
    mock_rank_res.outputs = {
        "click_logits": tf.make_tensor_proto(np.zeros((10, 1), dtype=np.float32)),
        "read_logits": tf.make_tensor_proto(np.zeros((10, 1), dtype=np.float32)),
        "share_logits": tf.make_tensor_proto(np.zeros((10, 1), dtype=np.float32)),
    }
    mock_ranking_stub.Predict.return_value = mock_rank_res
    
    with patch("app.main.retrieval_stub", mock_retrieval_stub), \
         patch("app.main.ranking_stub", mock_ranking_stub):
        response = client.get("/recommend/user_9999")
        
    assert response.status_code == 200
    data = response.json()
    
    item_ids = [item["item_id"] for item in data]
    assert "item_9991" not in item_ids
    
    assert len(data) > 0
    assert any(item["item_id"] == "item_9992" for item in data)
