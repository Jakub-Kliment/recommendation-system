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

@patch("app.main.get_db_cursor")
def test_recommend_success(mock_get_db_cursor):
    mock_cursor = MagicMock()
    mock_get_db_cursor.return_value.__enter__.return_value = mock_cursor

    dummy_emb_list = [0.1] * 384
    dummy_emb_str = str(dummy_emb_list)
    
    mock_cursor.fetchone.side_effect = [
        (dummy_emb_str, 25, 'male', 'US', 10, 'Tech', 'free', 'mobile'), 
    ]
    
    mock_cursor.fetchall.side_effect = [
        [("item_A",), ("item_B",)], # history
        [ # candidates
            ("item_101", "Test Item 1", "Tech", None, "en", "[0.1, 0.2]", 0.95),
            ("item_102", "Test Item 2", "AI", None, "en", "[0.3, 0.4]", 0.90)
        ]
    ]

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

@patch("app.main.get_db_cursor")
def test_track_interaction_failure(mock_get_db_cursor):
    mock_get_db_cursor.return_value.__enter__.side_effect = Exception("DB Error")
    
    payload = {
        "user_id": "user_123",
        "item_id": "item_456",
        "interaction_type": "click"
    }
    
    response = client.post("/track", json=payload)
    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to save interaction"

@patch("app.main.redis_client")
def test_recommend_redis_failure(mock_redis):
    # Simulate Redis connection error
    mock_redis.get.side_effect = Exception("Redis Down")
    
    with patch("app.main.user_model", MagicMock()):
        with patch("app.main.get_db_cursor") as mock_db:
            mock_cursor = MagicMock()
            mock_db.return_value.__enter__.return_value = mock_cursor
            
            # Setup for successful DB fallback
            mock_cursor.fetchone.return_value = (str([0.1]*384), 25, 'male', 'US', 10, 'Tech', 'free', 'mobile')
            mock_cursor.fetchall.side_effect = [
                [], # history
                [("item_101", "Fallback Item", "Tech", None, "en", "[0.1]", 0.9)] # candidates
            ]
            
            response = client.get("/recommend/user_123")
            
    # Should still succeed by hitting DB
    assert response.status_code == 200
    assert response.json()[0]["item_id"] == "item_101"

@patch("app.main.ranking_model")
def test_ranking_model_failure(mock_ranker):
    # Simulate Ranking Model crashing
    mock_ranker.side_effect = Exception("TensorFlow Error")
    
    with patch("app.main.user_model", MagicMock()):
        with patch("app.main.get_db_cursor") as mock_db:
            mock_cursor = MagicMock()
            mock_db.return_value.__enter__.return_value = mock_cursor
            
            mock_cursor.fetchone.return_value = (str([0.1]*384), 25, 'male', 'US', 10, 'Tech', 'free', 'mobile')
            mock_cursor.fetchall.side_effect = [
                [], 
                [("item_101", "Unranked Item", "Tech", None, "en", "[0.1]", 0.5)]
            ]
            
            response = client.get("/recommend/user_123")
            
    # Should fallback to retrieval order
    assert response.status_code == 200
    assert response.json()[0]["item_id"] == "item_101"

@patch("app.main.get_db_cursor")
def test_recommend_cold_start_fallback(mock_get_db_cursor):
    """Verify that new users receive trending recommendations instead of 404."""
    mock_cursor = MagicMock()
    mock_get_db_cursor.return_value.__enter__.return_value = mock_cursor
    
    mock_cursor.fetchone.return_value = None
    
    mock_cursor.fetchall.side_effect = [
        [], # history (user not found/empty)
        [("item_999", "Trending Item", "Viral", 500)] # trending items
    ]
    
    with patch("app.main.user_model", MagicMock()):
        response = client.get("/recommend/new_user")
    
    assert response.status_code == 200
    data = response.json()
    
    assert len(data) == 1
    assert data[0]["item_id"] == "item_999"
    assert data[0]["title"] == "Trending Item"

def test_recommend_model_not_loaded():
    with patch("app.main.user_model", None):
        response = client.get("/recommend/user_123")
    
    assert response.status_code == 500
    assert response.json()["detail"] == "Model not loaded"

@patch("app.main.redis_client")
def test_recommend_cache_hit(mock_redis):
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
    
    mock_redis.get.assert_called_with("rec:user_123:10")

@patch("app.main.get_db_cursor")
@patch("app.main.redis_client")
def test_recommend_cache_miss_saves_to_redis(mock_redis, mock_get_db_cursor):
    mock_redis.get.return_value = None
    mock_cursor = MagicMock()
    mock_get_db_cursor.return_value.__enter__.return_value = mock_cursor
    
    dummy_emb_list = [0.1] * 384
    dummy_emb_str = str(dummy_emb_list)
    mock_cursor.fetchone.return_value = (dummy_emb_str, 25, 'male', 'US', 10, 'Tech', 'free', 'mobile')
    
    mock_cursor.fetchall.side_effect = [
        [], # history
        [("item_101", "New Item", "Tech", None, "en", "[0.1, 0.2]", 0.95)] # candidates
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
    
    mock_cursor.execute.assert_called_once()
    sql_call = mock_cursor.execute.call_args[0][0]
    params = mock_cursor.execute.call_args[0][1]
    
    assert "INSERT INTO Interactions" in sql_call
    assert params[0] == "user_123"
    assert params[1] == "item_456"
    assert params[2] == "click"
    assert params[3] == 30
    assert '"source": "web"' in params[4]

@patch("app.main.subprocess.run")
def test_trigger_retraining_success(mock_subprocess):
    mock_subprocess.return_value.returncode = 0
    mock_subprocess.return_value.stdout = "Training Done"
    
    response = client.post("/admin/retrain")
    assert response.status_code == 200
    assert response.json()["status"] == "training_started"
    
    mock_subprocess.assert_called_once()
    assert "train.py" in mock_subprocess.call_args[0][0][1]

@patch("app.main.subprocess.run")
def test_trigger_retraining_failure(mock_subprocess):
    mock_subprocess.return_value.returncode = 1
    mock_subprocess.return_value.stderr = "Training Error"
    
    response = client.post("/admin/retrain")
    assert response.status_code == 200
    
    mock_subprocess.assert_called_once()
