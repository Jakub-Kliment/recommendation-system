import pytest
from unittest.mock import MagicMock, patch
import os
import numpy as np
import datetime
from app.main import RecsysContainer

@patch("app.main.redis.Redis")
@patch("app.main.KafkaProducer")
@patch("app.main.grpc.insecure_channel")
@patch("app.main.prediction_service_pb2_grpc.PredictionServiceStub")
def test_container_init_clients(mock_stub, mock_channel, mock_kafka, mock_redis):
    """Verify that init_clients initializes all sub-clients."""
    container = RecsysContainer()
    
    # Mock Redis ping
    mock_redis_instance = mock_redis.return_value
    mock_redis_instance.ping.return_value = True
    
    container.init_clients()
    
    assert container.redis_client is not None
    assert container.kafka_producer is not None
    assert container.retrieval_stub is not None
    assert container.ranking_stub is not None

def test_rank_candidates_with_mock_tfs():
    """Verify rank_candidates logic when TFS returns valid scores."""
    container = RecsysContainer()
    container.ranking_stub = MagicMock()
    container.registry = MagicMock()
    container.registry.get_active_version.return_value = "1"
    
    # Setup inputs
    user_profile = (str([0.1]*384), 25, "m", "US", 10, "Tech", "free", "phone")
    user_history = ["i1"] * 10
    candidates = [
        ("c1", "Title 1", "Tech", datetime.datetime.now(), "en", str([0.1]*384), 0.5)
    ]
    
    # Mock TFS Response
    mock_response = MagicMock()
    mock_response.outputs = {
        "click_logits": MagicMock(),
        "read_logits": MagicMock(),
        "share_logits": MagicMock()
    }
    
    # Helper to mock tf.make_ndarray for the response outputs
    with patch("app.main.tf.make_ndarray") as mock_make_ndarray:
        mock_make_ndarray.side_effect = [
            np.array([[2.0]]), # click
            np.array([[1.0]]), # read
            np.array([[0.0]])  # share
        ]
        container.ranking_stub.Predict.return_value = mock_response
        
        ranked = container.rank_candidates(user_profile, user_history, candidates)
        
        assert len(ranked) == 1
        assert ranked[0]["item_id"] == "c1"
        assert ranked[0]["score"] > 0 # Sigmoids will be positive

def test_fetch_user_profile_redis_hydration():
    """Verify that fetch_user_profile hydrates Redis on cache miss."""
    container = RecsysContainer()
    container.redis_client = MagicMock()
    container.redis_client.get.return_value = None # Cache miss
    
    mock_row = ("[0.1, 0.2]", 25, "m", "US", 10, "Tech", "f", "p")
    
    with patch("app.main.get_db_cursor") as mock_cursor_cm:
        mock_cursor = mock_cursor_cm.return_value.__enter__.return_value
        mock_cursor.fetchone.return_value = mock_row
        
        profile = container.fetch_user_profile("u1")
        
        assert profile == mock_row
        # Verify setex was called to hydrate cache
        assert container.redis_client.setex.called
        args = container.redis_client.setex.call_args[0]
        assert args[0] == "user:profile:u1"

@pytest.mark.anyio
async def test_lifespan_logic():
    """Verify lifespan initialization and cleanup."""
    mock_app = MagicMock()
    from app.main import lifespan
    
    with patch("app.main.container") as mock_container:
        async with lifespan(mock_app):
            mock_container.init_clients.assert_called_once()
        mock_container.close.assert_called_once()
