import pytest
import psycopg2
import os
import numpy as np
from unittest.mock import MagicMock
from app.main import app, get_container, RecsysContainer
from app.services.model_registry import ModelRegistryService

@pytest.fixture(autouse=True)
def mock_recsys_container():
    """
    Automatically mock the RecsysContainer for all tests.
    """
    mock_container = MagicMock()
    
    # Mock external clients
    mock_container.retrieval_stub = MagicMock()
    mock_container.ranking_stub = MagicMock()
    mock_container.redis_client = None
    mock_container.registry = MagicMock(spec=ModelRegistryService)
    
    # Mock logic methods with correct signatures
    mock_container.fetch_user_profile.return_value = None
    mock_container.fetch_user_history.return_value = [""] * 10
    mock_container.predict_user_embedding.return_value = [0.1] * 128
    mock_container.search_items.return_value = []
    mock_container.get_trending_items.return_value = []
    
    # Helper to convert tuples to dicts
    def mock_rank(profile, history, candidates, version_label='stable'):
        if not candidates: return []
        if isinstance(candidates[0], dict): return candidates
        return [{"item_id": r[0], "title": r[1], "category": r[2], "publish_date": "None", "score": 0.5} for r in candidates]

    mock_container.rank_candidates.side_effect = mock_rank
    mock_container.save_interaction.return_value = None
    
    # Override the dependency
    app.dependency_overrides[get_container] = lambda: mock_container
    yield mock_container
    app.dependency_overrides = {}

@pytest.fixture(scope="module")
def db_connection():
    # Connect to the DB service defined in docker-compose
    conn = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        database=os.getenv("POSTGRES_DB", "newsletter"),
        user=os.getenv("POSTGRES_USER", "user"),
        password=os.getenv("POSTGRES_PASSWORD", "password"),
        port=os.getenv("POSTGRES_PORT", "5432")
    )
    conn.autocommit = True
    yield conn
    conn.close()

@pytest.fixture(scope="module")
def seed_data(db_connection):
    cursor = db_connection.cursor()
    
    # IDs for test data
    test_user_id = "user_9999"
    test_item_id_1 = "item_9991"
    test_item_id_2 = "item_9992"
    
    # Cleanup previous runs
    cursor.execute("DELETE FROM Interactions WHERE user_id = %s;", (test_user_id,))
    cursor.execute("DELETE FROM Users WHERE user_id = %s;", (test_user_id,))
    cursor.execute("DELETE FROM Items WHERE item_id IN (%s, %s);", (test_item_id_1, test_item_id_2))
    
    # 1. Insert User
    user_emb = [0.1] * 384
    cursor.execute("""
        INSERT INTO Users (user_id, age, gender, region, visits, pref_cat, subscription, device, user_embedding)
        VALUES (%s, 25, 'male', 'US', 10, 'Tech', 'free', 'phone', %s)
    """, (test_user_id, str(user_emb)))

    # 2. Insert Items
    target_emb = [0.0] * 128
    target_emb[0] = 1.0
    noise_emb = [0.0] * 128
    noise_emb[1] = 1.0
    dummy_item_emb = [0.1] * 384
    
    cursor.execute("""
        INSERT INTO Items (item_id, category, title, lang, item_embedding, item_retrieval_embedding)
        VALUES 
        (%s, 'Tech', 'Integration Target', 'en', %s, %s),
        (%s, 'Tech', 'Integration Noise', 'en', %s, %s)
    """, (test_item_id_1, str(dummy_item_emb), str(target_emb), 
          test_item_id_2, str(dummy_item_emb), str(noise_emb)))
    
    # 3. Insert Interaction
    cursor.execute("""
        INSERT INTO Interactions (user_id, item_id, interaction_type, duration, interaction_embedding)
        VALUES (%s, %s, 'click', INTERVAL '10 seconds', %s)
    """, (test_user_id, test_item_id_1, str(dummy_item_emb)))

    yield
    
    # Cleanup
    cursor.execute("DELETE FROM Interactions WHERE user_id = %s;", (test_user_id,))
    cursor.execute("DELETE FROM Users WHERE user_id = %s;", (test_user_id,))
    cursor.execute("DELETE FROM Items WHERE item_id IN (%s, %s);", (test_item_id_1, test_item_id_2))
    cursor.close()
