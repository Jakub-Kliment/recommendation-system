import pytest
import tensorflow as tf
import numpy as np
import pandas as pd
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.main import app
from models.ranking_model import RankingModel
from models.user_model import UserModel
from models.item_model import ItemModel
from data_pipeline.build_ranking_dataset import build_ranking_dataset

def test_mtl_label_generation():
    """
    Verify that build_ranking_dataset generates the correct labels for different interaction types.
    """
    with patch("data_pipeline.build_ranking_dataset.build_training_dataframe") as mock_df, \
         patch("data_pipeline.build_ranking_dataset.load_items") as mock_items:
        
        # Mock Data with varied interaction types
        df_pos = pd.DataFrame({
            "user_id": ["u1", "u2", "u3"],
            "item_id": ["i1", "i2", "i3"],
            "interaction_type": ["click", "read", "share"],
            "user_embedding": ["[" + ",".join(["0.1"]*384) + "]"] * 3,
            "age": [20, 30, 40],
            "gender": ["male"] * 3,
            "region": ["US"] * 3,
            "visits": [1, 2, 3],
            "pref_cat": ["Tech"] * 3,
            "subscription": ["free"] * 3,
            "device": ["phone"] * 3,
            "item_embedding": ["[" + ",".join(["0.2"]*384) + "]"] * 3,
            "category": ["Tech"] * 3,
            "lang": ["en"] * 3,
            "title": ["T"] * 3,
            "publish_date": [1600000000] * 3,
            "history": [[""] * 10] * 3
        })
        mock_df.return_value = df_pos
        
        mock_items.return_value = pd.DataFrame({
            "item_id": ["i1", "i2", "i3", "i_neg"],
            "category": ["Tech"] * 4,
            "lang": ["en"] * 4,
            "title": ["T"] * 4,
            "publish_date": [1600000000] * 4,
            "item_embedding": ["[" + ",".join(["0.2"]*384) + "]"] * 4
        })
        
        # We need to disable shuffling or find another way to verify.
        # Let's patch df.sample in build_ranking_dataset to return as-is
        with patch("pandas.DataFrame.sample", lambda x, **kwargs: x):
            ds = build_ranking_dataset(negatives_per_positive=1, batch_size=10)
            iterator = iter(ds)
            features, labels = next(iterator)
        
        click_labels = labels["click_label"].numpy()
        read_labels = labels["read_label"].numpy()
        share_labels = labels["share_label"].numpy()
        
        # First 3 are positives (shuffling disabled)
        assert click_labels[0] == 1.0 # u1: click
        assert read_labels[0] == 0.0
        assert share_labels[0] == 0.0
        
        assert click_labels[1] == 1.0 # u2: read
        assert read_labels[1] == 1.0
        assert share_labels[1] == 0.0
        
        assert click_labels[2] == 1.0 # u3: share
        assert read_labels[2] == 0.0
        assert share_labels[2] == 1.0

def test_api_utility_score_calculation():
    """
    Test that the API correctly combines multiple model outputs into a utility score.
    """
    import app.main as main_module
    mock_model = MagicMock()
    
    mock_model.return_value = {
        "click_logits": tf.constant([[0.0]]),
        "read_logits": tf.constant([[0.0]]),
        "share_logits": tf.constant([[0.0]]),
    }
    
    # Store original to restore later
    original_ranking_model = main_module.ranking_model
    original_user_model = main_module.user_model
    
    main_module.ranking_model = mock_model
    main_module.user_model = MagicMock() 
    
    try:
        with patch("app.main._fetch_user_profile") as mock_profile, \
             patch("app.main._fetch_user_history") as mock_history, \
             patch("app.main._search_items") as mock_search, \
             patch("app.main.redis_client", None):
            
            mock_profile.return_value = (
                "[" + ",".join(["0.1"]*384) + "]", 25, "male", "US", 10, "Tech", "free", "phone"
            )
            mock_history.return_value = [""] * 10
            mock_search.return_value = [
                ("i1", "Title 1", "Tech", None, "en", "[" + ",".join(["0.2"]*384) + "]", 0.9)
            ]
            
            client = TestClient(app)
            response = client.get("/recommend/u1?k=1")
            assert response.status_code == 200
            data = response.json()
            
            assert data[0]["score"] >= 0.5
    finally:
        # Restore
        main_module.ranking_model = original_ranking_model
        main_module.user_model = original_user_model
