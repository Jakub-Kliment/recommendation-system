import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch
import sys
import os
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

@patch("app.main.get_db_cursor")
def test_recommend_success(mock_get_db_cursor):
    # Mock DB Cursor Context Manager
    mock_cursor = MagicMock()
    mock_get_db_cursor.return_value.__enter__.return_value = mock_cursor

    # Mock User Fetch Result (user_id="user_123")
    dummy_emb_list = [0.1] * 384
    dummy_emb_str = str(dummy_emb_list)
    
    # user_emb_str, age, gender, region, visits, pref_cat, subscription, device
    mock_cursor.fetchone.side_effect = [
        (dummy_emb_str, 25, 'male', 'US', 10, 'Tech', 'free', 'mobile'), 
    ]
    
    # Mock Recommendations Fetch Result
    mock_cursor.fetchall.return_value = [
        ("item_101", "Test Item 1", "Tech", 0.95),
        ("item_102", "Test Item 2", "AI", 0.90)
    ]

    # Mock User Model
    mock_model = MagicMock()
    mock_output_tensor = MagicMock()
    mock_output_tensor.numpy.return_value = np.zeros((1, 128), dtype=np.float32)
    mock_model.return_value = mock_output_tensor

    with patch("app.main.user_model", mock_model):
        response = client.get("/recommend/user_123")
        
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 2
    assert data[0]["item_id"] == "item_101"
    assert data[0]["score"] == 0.95
    assert data[1]["title"] == "Test Item 2"

@patch("app.main.get_db_cursor")
def test_recommend_cold_start_fallback(mock_get_db_cursor):
    mock_cursor = MagicMock()
    mock_get_db_cursor.return_value.__enter__.return_value = mock_cursor
    
    mock_cursor.fetchone.return_value = None
    
    # Mock Trending Items Result
    mock_cursor.fetchall.return_value = [
        ("item_999", "Trending Item", "Viral", 500)
    ]
    
    # We need user_model to be not None to pass the first check
    with patch("app.main.user_model", MagicMock()):
        response = client.get("/recommend/new_user")
    
    assert response.status_code == 200
    data = response.json()
    
    # Assert we got the trending item
    assert len(data) == 1
    assert data[0]["item_id"] == "item_999"
    assert data[0]["title"] == "Trending Item"
    
    # Verify the Trending SQL query was executed
    assert mock_cursor.execute.call_count >= 2
    
    last_sql_call = mock_cursor.execute.call_args_list[-1]
    sql_query = last_sql_call[0][0]
    
    assert "COUNT(int.interaction_id)" in sql_query
    assert "ORDER BY popularity DESC" in sql_query

def test_recommend_model_not_loaded():
    # Ensure user_model is None
    with patch("app.main.user_model", None):
        response = client.get("/recommend/user_123")
    
    assert response.status_code == 500
    assert response.json()["detail"] == "Model not loaded"

@patch("app.main.redis_client")
def test_recommend_cache_hit(mock_redis):
    # Mock Cached Data
    cached_recs = [
        {"item_id": "item_201", "title": "Cached Item", "category": "News", "score": 0.99}
    ]
    import json
    mock_redis.get.return_value = json.dumps(cached_recs)
    
    with patch("app.main.user_model", MagicMock()):
        response = client.get("/recommend/user_123")
        
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["item_id"] == "item_201"
    assert data[0]["title"] == "Cached Item"
    
    # Verify Redis get was called
    mock_redis.get.assert_called_with("rec:user_123:10")

@patch("app.main.get_db_cursor")
@patch("app.main.redis_client")
def test_recommend_cache_miss_saves_to_redis(mock_redis, mock_get_db_cursor):
    # Mock Redis Miss
    mock_redis.get.return_value = None
    
    # Mock DB & Model
    mock_cursor = MagicMock()
    mock_get_db_cursor.return_value.__enter__.return_value = mock_cursor
    
    dummy_emb_list = [0.1] * 384
    dummy_emb_str = str(dummy_emb_list)
    mock_cursor.fetchone.return_value = (dummy_emb_str, 25, 'male', 'US', 10, 'Tech', 'free', 'mobile')
    
    mock_cursor.fetchall.return_value = [
        ("item_101", "New Item", "Tech", 0.95)
    ]
    
    mock_model = MagicMock()
    mock_output_tensor = MagicMock()
    mock_output_tensor.numpy.return_value = np.zeros((1, 128), dtype=np.float32)
    mock_model.return_value = mock_output_tensor

    with patch("app.main.user_model", mock_model):
        response = client.get("/recommend/user_123")
        
    assert response.status_code == 200
    data = response.json()
    assert data[0]["item_id"] == "item_101"
    
    # Verify Redis setex was called
    assert mock_redis.setex.called
    args, _ = mock_redis.setex.call_args
    assert args[0] == "rec:user_123:10"
    assert args[1] == 3600
    assert "New Item" in args[2]

@patch("app.main.get_db_cursor")
def test_track_interaction(mock_get_db_cursor):
    mock_cursor = MagicMock()
    mock_get_db_cursor.return_value.__enter__.return_value = mock_cursor
    
    payload = {
        "user_id": "user_123",
        "item_id": "item_456",
        "interaction_type": "click",
        "duration": 30,
        "event_data": {"source": "web"}
    }
    
    response = client.post("/track", json=payload)
    
    assert response.status_code == 200
    assert response.json() == {"status": "captured"}
    
    # Verify DB Insert
    mock_cursor.execute.assert_called_once()
    sql_call = mock_cursor.execute.call_args[0][0]
    params = mock_cursor.execute.call_args[0][1]
    
    assert "INSERT INTO Interactions" in sql_call
    assert params[0] == "user_123"
    assert params[1] == "item_456"
    assert params[2] == "click"
    assert params[3] == 30
    assert '"source": "web"' in params[4]
    
    
