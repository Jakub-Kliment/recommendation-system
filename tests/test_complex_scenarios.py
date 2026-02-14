import pytest
import datetime
from fastapi.testclient import TestClient
from unittest.mock import MagicMock
import numpy as np
import tensorflow as tf
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.main import app
from data_pipeline.db_connection import get_db_cursor

client = TestClient(app)

@pytest.fixture
def clean_db():
    with get_db_cursor(commit=True) as cursor:
        cursor.execute("TRUNCATE TABLE Interactions, Items, Users CASCADE")
    yield
    with get_db_cursor(commit=True) as cursor:
        cursor.execute("TRUNCATE TABLE Interactions, Items, Users CASCADE")

@pytest.mark.e2e
def test_scenario_preference_learning(clean_db, mock_recsys_container):
    # Setup Real DB Data
    with get_db_cursor(commit=True) as cursor:
        sports_vec = [0.1] * 384
        cursor.execute("""
            INSERT INTO Users (user_id, age, gender, region, pref_cat, user_embedding)
            VALUES ('sports_fan', 25, 'male', 'US', 'Sports', %s)
        """, (str(sports_vec),))

        for i in range(1, 11):
            cursor.execute(f"INSERT INTO Items (item_id, title, category, lang, publish_date, item_embedding) VALUES ('sport_{i}', 'Sports {i}', 'Sports', 'en', NOW(), %s)", (str(sports_vec),))
            cursor.execute(f"INSERT INTO Items (item_id, title, category, lang, publish_date, item_embedding) VALUES ('pol_{i}', 'Politics {i}', 'Politics', 'en', NOW(), %s)", (str(sports_vec),))

    # Mock container logic
    mock_recsys_container.predict_user_embedding.return_value = [0.1]*128
    mock_recsys_container.fetch_user_profile.return_value = (str([0.1]*384), 25, 'male', 'US', 1, 'Sports', 'free', 'phone')
    
    # Mock search_items to return some candidates
    mock_recsys_container.search_items.return_value = [
        ('sport_6', 'Sports 6', 'Sports', None, 'en', str([0.1]*384), 0.9),
        ('sport_7', 'Sports 7', 'Sports', None, 'en', str([0.1]*384), 0.8)
    ]
    
    scores = [
        {"item_id": "sport_6", "title": "Sports 6", "category": "Sports", "score": 0.9, "publish_date": "None"},
        {"item_id": "sport_7", "title": "Sports 7", "category": "Sports", "score": 0.8, "publish_date": "None"}
    ]
    mock_recsys_container.rank_candidates.return_value = scores

    response = client.get("/recommend/sports_fan?k=2")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 2
    assert all("sport" in item["item_id"] for item in data)

@pytest.mark.e2e
def test_scenario_cold_start_trending(clean_db, mock_recsys_container):
    mock_recsys_container.fetch_user_profile.return_value = None
    mock_recsys_container.get_trending_items.return_value = [
        {"item_id": "trending_5", "title": "Trend 5", "category": "Tech", "score": 100.0, "publish_date": "None"},
        {"item_id": "trending_4", "title": "Trend 4", "category": "Tech", "score": 80.0, "publish_date": "None"},
        {"item_id": "trending_3", "title": "Trend 3", "category": "Tech", "score": 60.0, "publish_date": "None"}
    ]

    response = client.get("/recommend/new_user?k=3")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 3
    assert data[0]["item_id"] == "trending_5"
