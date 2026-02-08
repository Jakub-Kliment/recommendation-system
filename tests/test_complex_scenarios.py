import pytest
from fastapi.testclient import TestClient
import subprocess
import sys
import os
import time
import numpy as np
import asyncio
from contextlib import contextmanager

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.main import app, reload_models
from data_pipeline.db_connection import get_db_cursor

client = TestClient(app)

def run_training_pipeline():
    """Runs Retrieval training, Indexing, and Ranking training scripts."""
    env = os.environ.copy()
    env["RETRIEVAL_EPOCHS"] = "20"
    env["RANKING_EPOCHS"] = "30"
    
    # 1. Retrieval
    script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../scripts/train.py'))
    res = subprocess.run([sys.executable, script_path], capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Retrieval Train failed: {res.stderr}")

    # 2. Indexing
    index_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../scripts/index_items.py'))
    res = subprocess.run([sys.executable, index_path], capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Indexing failed: {res.stderr}")

    # 3. Ranking
    ranker_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../scripts/train_ranker.py'))
    res = subprocess.run([sys.executable, ranker_path], capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Ranking Train failed: {res.stderr}")

@contextmanager
def clean_db():
    with get_db_cursor(commit=True) as cursor:
        cursor.execute("TRUNCATE TABLE Interactions, Items, Users CASCADE")
    yield
    # Optional cleanup after

@pytest.mark.e2e
def test_scenario_preference_learning():
    """
    Scenario: The 'Sports Fan'.
    User interacts ONLY with Sports items.
    System should recommend unread Sports items over Politics items.
    """
    with clean_db():
        with get_db_cursor(commit=True) as cursor:
            # 1. Create Embeddings (Simplified: Sports=[1,0...], Politics=[0,1...])
            # This ensures vector similarity is maximized for the right category
            sports_vec = [0.0] * 384
            sports_vec[0] = 1.0 # First dim is Sports
            
            politics_vec = [0.0] * 384
            politics_vec[1] = 1.0 # Second dim is Politics
            
            # 2. Create User
            # User embedding init doesn't matter much as it gets learned/overwritten by model usually,
            # but for cold start it matters. We'll give them a generic one.
            cursor.execute("""
                INSERT INTO Users (user_id, age, gender, region, pref_cat, user_embedding)
                VALUES ('sports_fan', 25, 'male', 'US', 'Sports', %s)
            """, (str([0.1]*384),))
            
            # 3. Create Items (50 Sports, 50 Politics)
            sports_ret_vec = [0.0] * 128
            sports_ret_vec[0] = 1.0
            
            pol_ret_vec = [0.0] * 128
            pol_ret_vec[1] = 1.0

            for i in range(1, 51):
                cursor.execute(f"""
                    INSERT INTO Items (item_id, title, category, lang, publish_date, item_retrieval_embedding, item_embedding)
                    VALUES 
                    ('sport_{i}', 'Sports News {i}', 'Sports', 'en', NOW(), %s, %s)
                """, (str(sports_ret_vec), str(sports_vec)))
                
                cursor.execute(f"""
                    INSERT INTO Items (item_id, title, category, lang, publish_date, item_retrieval_embedding, item_embedding)
                    VALUES 
                    ('pol_{i}', 'Politics News {i}', 'Politics', 'en', NOW(), %s, %s)
                """, (str(pol_ret_vec), str(politics_vec)))

            # 4. Interactions: User clicks, reads, and shares FIRST 25 sports items
            for i in range(1, 26):
                # All are clicks
                cursor.execute("INSERT INTO Interactions (user_id, item_id, interaction_type, action_time) VALUES ('sports_fan', %s, 'click', NOW())", (f'sport_{i}',))
                
                # Some are reads (80%)
                if i % 5 != 0:
                    cursor.execute("INSERT INTO Interactions (user_id, item_id, interaction_type, action_time) VALUES ('sports_fan', %s, 'read', NOW())", (f'sport_{i}',))
                
                # Some are shares (20%)
                if i % 5 == 0:
                    cursor.execute("INSERT INTO Interactions (user_id, item_id, interaction_type, action_time) VALUES ('sports_fan', %s, 'share', NOW())", (f'sport_{i}',))
            
        # 5. Train
        print("Training for Preference Scenario...")
        run_training_pipeline()
        
        # Reload models to pick up the newly trained ones
        asyncio.run(reload_models())
        
        # 6. Recommend
        with TestClient(app) as tc:
            # Expect top recommendation to be a Sports item
            response = tc.get("/recommend/sports_fan?k=1")
            assert response.status_code == 200
            recs = response.json()
            
            assert len(recs) == 1
            assert recs[0]['category'] == 'Sports'
            
            # Ensure read items are NOT recommended
            rec_ids = [r['item_id'] for r in recs]
            assert 'sport_1' not in rec_ids
            assert 'sport_2' not in rec_ids

@pytest.mark.e2e
def test_scenario_cold_start_trending():
    """
    Scenario: The 'New User'.
    User has NO history.
    System should recommend items that are Popular (Trending).
    """
    with clean_db():
        with get_db_cursor(commit=True) as cursor:
            # 1. Create Items
            # Item A: Viral (100 clicks)
            # Item B: Niche (0 clicks)
            cursor.execute("""
                INSERT INTO Items (item_id, title, category, lang, publish_date, item_retrieval_embedding, item_embedding)
                VALUES 
                ('viral_item', 'Viral Video', 'Entertainment', 'en', NOW(), %s, %s),
                ('niche_item', 'Boring Text', 'Misc', 'en', NOW(), %s, %s)
            """, (str([0.1]*128), str([0.1]*384), str([0.1]*128), str([0.1]*384)))
            
            # 2. Create User (Target)
            cursor.execute("INSERT INTO Users (user_id, age) VALUES ('newbie', 18)")
            
            # 3. Create Crowd Users (to generate clicks)
            cursor.execute("INSERT INTO Users (user_id) VALUES ('u1'), ('u2'), ('u3')")
            
            # 4. Create Interactions (The Crowd loves Viral Item)
            cursor.execute("""
                INSERT INTO Interactions (user_id, item_id, interaction_type, action_time)
                VALUES 
                ('u1', 'viral_item', 'click', NOW()),
                ('u2', 'viral_item', 'share', NOW()),
                ('u3', 'viral_item', 'like', NOW())
            """)
            
        with TestClient(app) as tc:
            response = tc.get("/recommend/ghost_user?k=2")
            assert response.status_code == 200
            recs = response.json()
            
            # Should receive the Viral Item because it has interactions
            rec_ids = [r['item_id'] for r in recs]
            assert 'viral_item' in rec_ids
            assert 'niche_item' not in rec_ids
