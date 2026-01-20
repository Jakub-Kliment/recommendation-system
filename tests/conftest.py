import pytest
import psycopg2
import os
import numpy as np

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
    # We need an interaction to test load_interactions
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
