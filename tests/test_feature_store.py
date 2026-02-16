import pytest
import json
import numpy as np
from unittest.mock import MagicMock, patch
from app.main import RecsysContainer

def test_fetch_user_profile_cache_hit():
    container = RecsysContainer()
    container.redis_client = MagicMock()
    
    mock_profile = {
        "embedding": "[0.1, 0.2]",
        "age": 25,
        "gender": "male",
        "region": "US",
        "visits": 10,
        "pref_cat": "Tech",
        "subscription": "free",
        "device": "phone"
    }
    container.redis_client.get.return_value = json.dumps(mock_profile)
    
    profile = container.fetch_user_profile("u1")
    
    assert profile == ("[0.1, 0.2]", 25, "male", "US", 10, "Tech", "free", "phone")
    container.redis_client.get.assert_called_with("user:profile:u1")

@patch("app.main.get_db_cursor")
def test_fetch_user_profile_cache_miss_hydrates_redis(mock_cursor_cm):
    container = RecsysContainer()
    container.redis_client = MagicMock()
    container.redis_client.get.return_value = None # Cache miss
    
    mock_db_row = ("[0.1, 0.2]", 30, "female", "UK", 5, "News", "premium", "tablet")
    mock_cursor = mock_cursor_cm.return_value.__enter__.return_value
    mock_cursor.fetchone.return_value = mock_db_row
    
    profile = container.fetch_user_profile("u2")
    
    assert profile == mock_db_row
    # Check if redis was hydrated
    container.redis_client.setex.assert_called()
    call_args = container.redis_client.setex.call_args[0]
    assert call_args[0] == "user:profile:u2"
    assert json.loads(call_args[2])["age"] == 30

def test_fetch_user_history_cache_hit():
    container = RecsysContainer()
    container.redis_client = MagicMock()
    
    mock_history = ["item1", "item2", "item3"]
    container.redis_client.get.return_value = json.dumps(mock_history)
    
    history = container.fetch_user_history("u1", n=5)
    
    assert history == ["", "", "item1", "item2", "item3"]
    container.redis_client.get.assert_called_with("user:history:u1")

@patch("app.main.get_db_cursor")
def test_fetch_user_history_cache_miss_hydrates_redis(mock_cursor_cm):
    container = RecsysContainer()
    container.redis_client = MagicMock()
    container.redis_client.get.return_value = None # Miss
    
    mock_db_history = [("i1",), ("i2",)]
    mock_cursor = mock_cursor_cm.return_value.__enter__.return_value
    mock_cursor.fetchall.return_value = mock_db_history
    
    history = container.fetch_user_history("u3", n=2)
    
    assert history == ["i1", "i2"]
    container.redis_client.setex.assert_called_with("user:history:u3", 3600, json.dumps(["i1", "i2"]))

@patch("scripts.hydrate_feature_store.redis.Redis")
@patch("scripts.hydrate_feature_store.query_stream")
@patch("scripts.hydrate_feature_store.query")
def test_hydration_script_logic(mock_query, mock_query_stream, mock_redis_class):
    from scripts.hydrate_feature_store import hydrate
    
    mock_redis = mock_redis_class.return_value
    mock_pipe = mock_redis.pipeline.return_value
    
    # 1. Mock Users
    mock_user_df = [
        MagicMock(iterrows=lambda: iter([(0, {"user_id": "u1", "user_embedding": "[0.1]", "age": 20, "gender": "m", "region": "US", "visits": 1, "pref_cat": "T", "subscription": "f", "device": "p"})]))
    ]
    mock_query_stream.return_value = mock_user_df
    
    # 2. Mock History
    import pandas as pd
    mock_hist_df = pd.DataFrame({
        "user_id": ["u1"],
        "history": [["i1", "i2"]]
    })
    mock_query.return_value = mock_hist_df
    
    hydrate()
    
    # Verify Redis calls
    assert mock_pipe.setex.called
    # Check if both user profile and history were set
    calls = [c[0][0] for c in mock_pipe.setex.call_args_list]
    assert any("user:profile:u1" in c for c in calls)
    assert any("user:history:u1" in c for c in calls)
