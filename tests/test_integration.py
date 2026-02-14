import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock
import numpy as np
import tensorflow as tf
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.main import app

def test_full_recommendation_flow(mock_recsys_container):
    """
    Integration test using mocks for external logic but calling the API.
    """
    mock_recsys_container.fetch_user_profile.return_value = (str([0.1]*384), 25, 'm', 'US', 1, 'T', 'f', 'p')
    mock_recsys_container.search_items.return_value = [("i1", "T", "C", None, "en", str([0.1]*384), 0.9)]
    mock_recsys_container.rank_candidates.return_value = [{"item_id": "i1", "title": "T", "category": "C", "score": 0.9, "publish_date": "None"}]

    with TestClient(app) as tc:
        response = tc.get("/recommend/9999")
        assert response.status_code == 200
        assert len(response.json()) > 0
        assert response.json()[0]["item_id"] == "i1"
