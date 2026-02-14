import pytest
import hashlib
from unittest.mock import MagicMock, ANY
from fastapi.testclient import TestClient
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.main import app, _get_user_group

client = TestClient(app)

def test_user_group_assignment_distribution():
    counts = {"control": 0, "treatment": 0, "shadow": 0}
    num_users = 1000
    for i in range(num_users):
        group = _get_user_group(f"user_{i}")
        counts[group] += 1
    assert 750 <= counts["control"] <= 850
    assert 70 <= counts["treatment"] <= 130
    assert 70 <= counts["shadow"] <= 130

def test_user_group_consistency():
    user_id = "test_user_123"
    group1 = _get_user_group(user_id)
    group2 = _get_user_group(user_id)
    assert group1 == group2

def test_recommend_treatment_group(mock_recsys_container):
    # Find a user ID that maps to treatment
    user_id = None
    for i in range(100):
        if _get_user_group(f"u_{i}") == "treatment":
            user_id = f"u_{i}"
            break
    
    mock_recsys_container.fetch_user_profile.return_value = (str([0.1]*384), 25, 'male', 'US', 1, 'Tech', 'free', 'phone')
    mock_recsys_container.search_items.return_value = [("i1", "T1", "C1", None, "en", "[0.1]", 0.9)]
    mock_recsys_container.rank_candidates.return_value = [{"item_id": "i1", "title": "T1", "category": "C1", "score": 0.9, "publish_date": "None"}]

    response = client.get(f"/recommend/{user_id}")
    
    assert response.status_code == 200
    # to_thread passes arguments positionally
    mock_recsys_container.predict_user_embedding.assert_called_with(ANY, 'canary')
    assert response.json()[0]["experiment_group"] == "treatment"

def test_recommend_shadow_mode_triggers_task(mock_recsys_container):
    # Find a user ID that maps to shadow
    user_id = None
    for i in range(100):
        if _get_user_group(f"u_{i}") == "shadow":
            user_id = f"u_{i}"
            break
            
    mock_recsys_container.fetch_user_profile.return_value = (str([0.1]*384), 25, 'male', 'US', 1, 'Tech', 'free', 'phone')
    mock_recsys_container.search_items.return_value = [("i1", "T1", "C1", None, "en", "[0.1]", 0.9)]
    mock_recsys_container.rank_candidates.return_value = [{"item_id": "i1", "title": "T1", "category": "C1", "score": 0.9, "publish_date": "None"}]

    response = client.get(f"/recommend/{user_id}")
        
    assert response.status_code == 200
    mock_recsys_container.predict_user_embedding.assert_any_call(ANY, 'stable')
    assert response.json()[0]["experiment_group"] == "shadow"

def test_shadow_inference_logic():
    from app.main import _run_shadow_inference
    mock_deps = MagicMock()
    _run_shadow_inference(mock_deps, [], [], {}, [])
    
    mock_deps.predict_user_embedding.assert_called_with({}, version_label='canary')
    mock_deps.rank_candidates.assert_called_with([], [], [], version_label='canary')
