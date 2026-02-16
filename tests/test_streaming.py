import pytest
import json
from unittest.mock import MagicMock, patch
from scripts.kafka_stream import consume_stream
from app.main import RecsysContainer, InteractionEvent

@patch("scripts.kafka_stream.KafkaConsumer")
@patch("scripts.kafka_stream.redis.Redis")
def test_kafka_consumer_logic(mock_redis_class, mock_consumer_class):
    # Mock Redis
    mock_redis = mock_redis_class.return_value
    mock_redis.get.return_value = json.dumps(["i1", "i2"])
    
    # Mock Consumer
    mock_consumer = mock_consumer_class.return_value
    mock_message = MagicMock()
    mock_message.value = {"user_id": "u1", "item_id": "i3"}
    mock_consumer.__iter__.return_value = [mock_message]
    
    consume_stream()
    
    # Verify Redis Update
    # Should prepend i3 to [i1, i2] -> [i3, i1, i2]
    mock_redis.setex.assert_called()
    call_args = mock_redis.setex.call_args[0]
    assert call_args[0] == "user:history:u1"
    saved_hist = json.loads(call_args[2])
    assert saved_hist == ["i3", "i1", "i2"]

@patch("app.main.get_db_cursor")
def test_api_publishes_to_kafka(mock_cursor):
    container = RecsysContainer()
    container.kafka_producer = MagicMock()
    
    event = InteractionEvent(
        user_id="u1", 
        item_id="i1", 
        interaction_type="click", 
        duration=10
    )
    
    container.save_interaction(event)
    
    # Check DB call
    mock_cursor.return_value.__enter__.return_value.execute.assert_called()
    
    # Check Kafka call
    container.kafka_producer.send.assert_called()
    topic = container.kafka_producer.send.call_args[0][0]
    data = container.kafka_producer.send.call_args[0][1]
    
    assert topic == "interactions"
    assert data["user_id"] == "u1"
    assert data["item_id"] == "i1"
