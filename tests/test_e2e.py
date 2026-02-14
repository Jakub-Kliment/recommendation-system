import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, ANY
import numpy as np
import tensorflow as tf
import os
import sys
import urllib.parse
from hypothesis import given, strategies as st, settings

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.main import app, get_container

@pytest.mark.e2e
def test_full_system_lifecycle(mock_recsys_container):
    from data_pipeline.db_connection import get_db_cursor
    with get_db_cursor(commit=True) as cursor:
        cursor.execute("TRUNCATE TABLE Interactions, Items, Users CASCADE")
        dummy_384 = [0.1] * 384
        dummy_128 = [0.1] * 128
        cursor.execute("""
            INSERT INTO Users (user_id, age, gender, region, visits, pref_cat, subscription, device, user_embedding)
            VALUES ('e2e_user', 30, 'female', 'US', 50, 'Science', 'premium', 'pc', %s)
        """, (str(dummy_384),))
        cursor.execute("""
            INSERT INTO Items (item_id, title, category, lang, publish_date, item_retrieval_embedding, item_embedding)
            VALUES
            ('item_sci', 'Science Daily', 'Science', 'en', NOW(), %s::vector, %s),
            ('item_art', 'Art Weekly', 'Art', 'en', NOW() - INTERVAL '100 days', %s::vector, %s)
        """, (str(dummy_128), str(dummy_384), str(dummy_128), str(dummy_384)))

    mock_recsys_container.fetch_user_profile.return_value = (str([0.1]*384), 30, 'female', 'US', 50, 'Science', 'premium', 'pc')
    # search_items is mocked by default to [] in conftest, let's return our item
    mock_recsys_container.search_items.return_value = [('item_sci', 'Science Daily', 'Science', None, 'en', str([0.1]*384), 0.9)]

    with TestClient(app) as tc:
        response = tc.get("/recommend/e2e_user?k=5")
        assert response.status_code == 200
        data = response.json()
        assert len(data) > 0
        assert data[0]["item_id"] == "item_sci"

@settings(max_examples=10, deadline=None) 
@given(
    user_id=st.text(alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), min_codepoint=48, max_codepoint=122), min_size=1, max_size=20),
    k=st.integers(min_value=1, max_value=50)
)
def test_property_fuzzing(user_id, k):
    # Manual override instead of fixture to avoid Hypothesis/Pytest conflict
    mock_container = MagicMock()
    mock_container.retrieval_stub = MagicMock()
    mock_container.fetch_user_profile.return_value = None
    mock_container.get_trending_items.return_value = []
    
    app.dependency_overrides[get_container] = lambda: mock_container
    try:
        with TestClient(app) as tc:
            safe_user_id = urllib.parse.quote(user_id)
            response = tc.get(f"/recommend/{safe_user_id}?k={k}")
            assert response.status_code == 200
            assert len(response.json()) <= k
    finally:
        app.dependency_overrides = {}
