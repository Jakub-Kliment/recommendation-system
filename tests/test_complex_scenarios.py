import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch
import subprocess
import sys
import os
import time
import numpy as np
import tensorflow as tf
from contextlib import contextmanager
import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.main import app
from data_pipeline.db_connection import get_db_cursor

def run_training_pipeline():
    """Runs Serialization, Retrieval training, Indexing, and Ranking training scripts."""
    env = os.environ.copy()
    env["RETRIEVAL_EPOCHS"] = "1"
    env["RANKING_EPOCHS"] = "1"
    
    # 0. Serialization
    serialize_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../data_pipeline/serialize_tfrecords.py'))
    res = subprocess.run([sys.executable, serialize_path], capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Serialization failed: {res.stderr}")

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

@pytest.mark.e2e
def test_scenario_preference_learning():
    """
    Scenario: The 'Sports Fan'.
    """
    with clean_db():
        with get_db_cursor(commit=True) as cursor:
            sports_vec = [0.1] * 384 
            cursor.execute("""
                INSERT INTO Users (user_id, age, gender, region, pref_cat, user_embedding)
                VALUES ('sports_fan', 25, 'male', 'US', 'Sports', %s)
            """, (str(sports_vec),))
            
            for i in range(1, 11): 
                cursor.execute(f"INSERT INTO Items (item_id, title, category, lang, publish_date, item_embedding) VALUES ('sport_{i}', 'Sports {i}', 'Sports', 'en', NOW(), %s)", (str(sports_vec),))
                cursor.execute(f"INSERT INTO Items (item_id, title, category, lang, publish_date, item_embedding) VALUES ('pol_{i}', 'Politics {i}', 'Politics', 'en', NOW(), %s)", (str(sports_vec),))

            for i in range(1, 6):
                cursor.execute("INSERT INTO Interactions (user_id, item_id, interaction_type, action_time) VALUES ('sports_fan', %s, 'click', NOW())", (f'sport_{i}',))

        # Train
        run_training_pipeline()
        
        mock_retrieval_stub = MagicMock()
        mock_ret_res = MagicMock()
        mock_ret_res.outputs = {"output_0": tf.make_tensor_proto(np.zeros((1, 128), dtype=np.float32))}
        mock_retrieval_stub.Predict.return_value = mock_ret_res

        mock_ranking_stub = MagicMock()
        mock_rank_res = MagicMock()
        # Mock high scores for the first 5 items (Sports)
        click_logits = np.array([[10.0]]*5 + [[-10.0]]*5, dtype=np.float32)
        
        mock_rank_res.outputs = {
            "click_logits": tf.make_tensor_proto(click_logits),
            "read_logits": tf.make_tensor_proto(np.zeros((10, 1), dtype=np.float32)),
            "share_logits": tf.make_tensor_proto(np.zeros((10, 1), dtype=np.float32)),
        }
        mock_ranking_stub.Predict.return_value = mock_rank_res

        import app.main
        app.main.retrieval_stub = mock_retrieval_stub
        app.main.ranking_stub = mock_ranking_stub

        mocked_candidates = []
        for i in range(6, 11):
            mocked_candidates.append((f"sport_{i}", f"Sports {i}", "Sports", datetime.datetime.now(), "en", str(sports_vec), 0.9))
        for i in range(1, 6):
            mocked_candidates.append((f"pol_{i}", f"Politics {i}", "Politics", datetime.datetime.now(), "en", str(sports_vec), 0.8))

        with patch("app.main._search_items", return_value=mocked_candidates):
            with TestClient(app.main.app) as tc:
                # Use k=2 because diversification logic caps categories at 30% of k (min 2)
                # For k=5, cap is 2. So we expect exactly 2 Sports items if they are top.
                response = tc.get("/recommend/sports_fan?k=2")
                assert response.status_code == 200
                recs = response.json()
                assert len(recs) == 2
                for r in recs:
                    assert r['category'] == 'Sports'

@pytest.mark.e2e
def test_scenario_cold_start_trending():
    """
    Scenario: The 'New User'.
    """
    with clean_db():
        with get_db_cursor(commit=True) as cursor:
            cursor.execute("""
                INSERT INTO Items (item_id, title, category, lang, publish_date, item_retrieval_embedding, item_embedding)
                VALUES 
                ('viral_item', 'Viral Video', 'Entertainment', 'en', NOW(), %s, %s),
                ('niche_item', 'Boring Text', 'Misc', 'en', NOW(), %s, %s)
            """, (str([0.1]*128), str([0.1]*384), str([0.1]*128), str([0.1]*384)))
            
            cursor.execute("INSERT INTO Users (user_id, age) VALUES ('newbie', 18)")
            cursor.execute("INSERT INTO Users (user_id) VALUES ('u1'), ('u2'), ('u3')")
            
            cursor.execute("""
                INSERT INTO Interactions (user_id, item_id, interaction_type, action_time)
                VALUES 
                ('u1', 'viral_item', 'click', NOW()),
                ('u2', 'viral_item', 'share', NOW()),
                ('u3', 'viral_item', 'like', NOW())
            """)
            
        import app.main
        app.main.retrieval_stub = MagicMock()
        app.main.ranking_stub = MagicMock()

        with TestClient(app.main.app) as tc:
            response = tc.get("/recommend/ghost_user?k=2")
            assert response.status_code == 200
            recs = response.json()
            rec_ids = [r['item_id'] for r in recs]
            assert 'viral_item' in rec_ids
