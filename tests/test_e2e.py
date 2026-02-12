import pytest
from fastapi.testclient import TestClient
import subprocess
import sys
import os
import time
from unittest.mock import patch, MagicMock
import numpy as np
import tensorflow as tf

# Ensure app is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import app.main
from data_pipeline.db_connection import get_db_cursor

def run_training_script():
    # 0. Serialize
    serialize_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../data_pipeline/serialize_tfrecords.py'))
    res = subprocess.run([sys.executable, serialize_path], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Serialization failed: {res.stderr}")

    # 1. Train Retrieval Model
    script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../scripts/train.py'))
    result = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Retrieval Train failed: {result.stderr}")
        
    # 2. Train Ranking Model
    ranker_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../scripts/train_ranker.py'))
    result_ranker = subprocess.run([sys.executable, ranker_path], capture_output=True, text=True)
    if result_ranker.returncode != 0:
        raise RuntimeError(f"Ranking Train failed: {result_ranker.stderr}")
        
    return result.stdout + "\n" + result_ranker.stdout

@pytest.mark.e2e
def test_full_system_lifecycle():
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
        
        cursor.execute("""
            INSERT INTO Items (item_id, title, category, lang, publish_date, item_retrieval_embedding, item_embedding)
            VALUES ('item_read', 'Already Read', 'Science', 'en', NOW(), %s::vector, %s)
        """, (str(dummy_128), str(dummy_384)))
        
        cursor.execute("""
            INSERT INTO Interactions (user_id, item_id, interaction_type, action_time)
            VALUES ('e2e_user', 'item_read', 'click', NOW())
        """)

    print("Starting E2E Training...")
    run_training_script()
    
    # Mock gRPC
    mock_retrieval_stub = MagicMock()
    mock_ret_res = MagicMock()
    mock_ret_res.outputs = {"output_0": tf.make_tensor_proto(np.array([[0.1]*128], dtype=np.float32))}
    mock_retrieval_stub.Predict.return_value = mock_ret_res

    mock_ranking_stub = MagicMock()
    mock_rank_res = MagicMock()
    mock_rank_res.outputs = {
        "click_logits": tf.make_tensor_proto(np.zeros((10, 1), dtype=np.float32)),
        "read_logits": tf.make_tensor_proto(np.zeros((10, 1), dtype=np.float32)),
        "share_logits": tf.make_tensor_proto(np.zeros((10, 1), dtype=np.float32)),
    }
    mock_ranking_stub.Predict.return_value = mock_rank_res

    app.main.retrieval_stub = mock_retrieval_stub
    app.main.ranking_stub = mock_ranking_stub

    with TestClient(app.main.app) as tc:
        response = tc.get("/recommend/e2e_user?k=5")
        assert response.status_code == 200
        recs = response.json()
        rec_ids = [r['item_id'] for r in recs]
        assert 'item_read' not in rec_ids

@pytest.mark.e2e
def test_property_fuzzing():
    try:
        from hypothesis import given, strategies as st
        from hypothesis import settings, Verbosity
    except ImportError:
        pytest.skip("Hypothesis not installed")

    @given(user_id=st.text(min_size=1, max_size=20, alphabet=st.characters(blacklist_categories=("Cc", "Cs"))))
    @settings(max_examples=10, deadline=None) 
    def run_fuzz(user_id):
        mock_retrieval_stub = MagicMock()
        mock_ret_res = MagicMock()
        mock_ret_res.outputs = {"output_0": tf.make_tensor_proto(np.zeros((1, 128), dtype=np.float32))}
        mock_retrieval_stub.Predict.return_value = mock_ret_res

        app.main.retrieval_stub = mock_retrieval_stub
        app.main.ranking_stub = MagicMock()

        with patch("app.main.get_db_cursor") as mock_db:
            mock_cursor = MagicMock()
            mock_db.return_value.__enter__.return_value = mock_cursor
            mock_cursor.fetchone.return_value = None 
            mock_cursor.fetchall.return_value = [("item_fuzz", "Fuzz Item", "Test", 100)]
            
            with TestClient(app.main.app) as client:
                try:
                    response = client.get(f"/recommend/{user_id}")
                    assert response.status_code in [200, 404, 500] 
                except Exception as e:
                    pytest.fail(f"API crashed on input '{user_id}': {e}")

    run_fuzz()
