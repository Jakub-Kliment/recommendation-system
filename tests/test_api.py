import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch
import sys
import os
import numpy as np

# Ensure app is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

@patch("app.main.get_connection")
def test_recommend_success(mock_get_connection):
    # Mock DB Connection and Cursor
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_get_connection.return_value = mock_conn
    mock_conn.cursor.return_value = mock_cursor

    # Mock User Fetch Result (user_id=1)
    # We need a string that looks like a list/array for np.fromstring
    # The code does: user_emb = np.fromstring(user_emb_str[1:-1], sep=",")
    # So we provide "[0.1, 0.2, ...]"
    dummy_emb_list = [0.1] * 384
    dummy_emb_str = str(dummy_emb_list) # looks like "[0.1, 0.1, ...]"
    
    # user_emb_str, age, gender, region, visits, pref_cat, subscription, device
    mock_cursor.fetchone.side_effect = [
        (dummy_emb_str, 25, 'male', 'US', 10, 'Tech', 'free', 'mobile'), 
    ]
    
    # Mock Recommendations Fetch Result
    # item_id, title, category, similarity
    mock_cursor.fetchall.return_value = [
        (101, "Test Item 1", "Tech", 0.95),
        (102, "Test Item 2", "AI", 0.90)
    ]

    # Mock User Model
    mock_model = MagicMock()
    mock_output_tensor = MagicMock()
    # numpy() returns array, then [0] gets the first element, then tolist()
    # The code expects: query_vector_list = query_vector.numpy()[0].tolist()
    # So query_vector.numpy() should return shape (1, 128)
    mock_output_tensor.numpy.return_value = np.zeros((1, 128), dtype=np.float32)
    mock_model.return_value = mock_output_tensor

    # Patch the global user_model
    with patch("app.main.user_model", mock_model):
        response = client.get("/recommend/1")
        
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 2
    assert data[0]["item_id"] == 101
    assert data[0]["score"] == 0.95
    assert data[1]["title"] == "Test Item 2"

@patch("app.main.get_connection")
def test_recommend_user_not_found(mock_get_connection):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_get_connection.return_value = mock_conn
    mock_conn.cursor.return_value = mock_cursor
    
    # Return None for user fetch
    mock_cursor.fetchone.return_value = None
    
    # We need user_model to be not None
    with patch("app.main.user_model", MagicMock()):
        response = client.get("/recommend/999")
    
    assert response.status_code == 404
    assert response.json()["detail"] == "User not found"

def test_recommend_model_not_loaded():
    # Ensure user_model is None
    with patch("app.main.user_model", None):
        response = client.get("/recommend/1")
    
    assert response.status_code == 500
    assert response.json()["detail"] == "Model not loaded"
