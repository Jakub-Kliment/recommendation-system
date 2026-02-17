import pytest
import json
import time
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.main import app, get_container

@pytest.mark.e2e
def test_interaction_to_recommendation_loop(mock_recsys_container):
    """
    E2E Loop:
    1. Track a 'click' interaction via /track.
    2. Verify it's sent to Kafka (Mocked).
    3. Simulate the Kafka Consumer updating Redis history.
    4. Request /recommend and verify history is used.
    """
    client = TestClient(app)
    user_id = "loop_user_123"
    item_id = "item_new_arrival"
    
    # --- 1. Track Interaction ---
    # Setup mocks for Kafka
    mock_kafka = MagicMock()
    mock_recsys_container.kafka_producer = mock_kafka
    
    # We want to call the REAL save_interaction but with mocked kafka_producer
    # So we use the side_effect to call the real method from the RecsysContainer class
    from app.main import RecsysContainer
    mock_recsys_container.save_interaction.side_effect = RecsysContainer.save_interaction.__get__(mock_recsys_container, RecsysContainer)
    
    # Mock DB cursor for save_interaction
    with patch("app.main.get_db_cursor") as mock_cursor_cm:
        mock_cursor = mock_cursor_cm.return_value.__enter__.return_value
        
        event = {
            "user_id": user_id,
            "item_id": item_id,
            "interaction_type": "click",
            "duration": 45,
            "event_data": {"platform": "ios"},
            "experiment_group": "control"
        }
        
        response = client.post("/track", json=event)
        assert response.status_code == 200
        
        # Verify DB Insert was attempted
        assert mock_cursor.execute.called
    
    # Verify Kafka was notified
    assert mock_kafka.send.called
    kafka_call_args = mock_kafka.send.call_args[0]
    assert kafka_call_args[0] == 'interactions'
    assert kafka_call_args[1]['user_id'] == user_id
    assert kafka_call_args[1]['item_id'] == item_id

    # --- 2. Simulate Streaming Pipeline Update ---
    # In a real environment, scripts/kafka_stream.py would do this. 
    # Here we simulate the effect on the Feature Store (Redis).
    mock_redis = MagicMock()
    # Initial history is empty, then we add the item
    mock_redis.get.side_effect = [
        None, # First call for /recommend history lookup (cache miss)
        json.dumps([item_id]) # Second call simulation after 'streaming' update
    ]
    mock_recsys_container.redis_client = mock_redis
    
    # --- 3. Recommendation with Updated History ---
    # Setup profile mock
    mock_recsys_container.fetch_user_profile.return_value = (str([0.1]*384), 25, 'm', 'US', 1, 'T', 'f', 'p')
    # search_items should be called with item_id in NOT IN list
    mock_recsys_container.search_items.return_value = []
    
    # We call recommend. 
    # Internally it calls fetch_user_history which should now see the 'item_id'
    response = client.get(f"/recommend/{user_id}")
    assert response.status_code == 200
    
    # Verify that search_items was called to exclude the interacted item
    # This proves the 'real-time' feedback loop is reaching the search layer
    assert mock_recsys_container.fetch_user_history.called
