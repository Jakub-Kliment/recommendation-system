import pytest
import tensorflow as tf
import numpy as np
import pandas as pd
from unittest.mock import MagicMock, patch
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.ranking_model import RankingModel
from models.user_model import UserModel
from models.item_model import ItemModel
from data_pipeline.build_ranking_dataset import build_ranking_dataset

@pytest.fixture
def mock_vocabularies():
    return {
        "gender": ["male", "female"],
        "region": ["US", "UK"],
        "pref_cat": ["Tech", "Health"],
        "subscription": ["free", "premium"],
        "device": ["mobile", "pc"],
        "category": ["Tech", "Health"],
        "lang": ["en", "fr"],
        "item_id": ["i_A", "i_B"]
    }

def test_ranking_model_shape(mock_vocabularies):
    """
    Verify that the Ranking Model accepts User+Item features and outputs multiple scores.
    """
    user_model = UserModel(mock_vocabularies)
    item_model = ItemModel(mock_vocabularies)
    ranker = RankingModel(user_model, item_model)
    
    batch_size = 5
    
    # Mock Features
    inputs = {
        # User Features
        "user_embedding": tf.random.normal((batch_size, 384)),
        "age": tf.zeros((batch_size,), dtype=tf.int32),
        "visits": tf.zeros((batch_size,), dtype=tf.int32),
        "gender": tf.constant(["male"] * batch_size, dtype=tf.string),
        "region": tf.constant(["US"] * batch_size, dtype=tf.string),
        "pref_cat": tf.constant(["Tech"] * batch_size, dtype=tf.string),
        "subscription": tf.constant(["free"] * batch_size, dtype=tf.string),
        "device": tf.constant(["mobile"] * batch_size, dtype=tf.string),
        "history": tf.constant([["i_A"]*10] * batch_size, dtype=tf.string),
        
        # Item Features
        "item_embedding": tf.random.normal((batch_size, 384)),
        "category": tf.constant(["Tech"] * batch_size, dtype=tf.string),
        "lang": tf.constant(["en"] * batch_size, dtype=tf.string),
        "publish_date": tf.zeros((batch_size,), dtype=tf.int64),
    }
    
    # Call Model
    predictions = ranker(inputs)
    
    # Assertions
    assert "click_logits" in predictions
    assert "read_logits" in predictions
    assert "share_logits" in predictions
    
    assert predictions["click_logits"].shape == (batch_size, 1)
    assert predictions["read_logits"].shape == (batch_size, 1)
    assert predictions["share_logits"].shape == (batch_size, 1)

@patch("data_pipeline.build_ranking_dataset.build_training_dataframe")
@patch("data_pipeline.build_ranking_dataset.load_items")
def test_build_ranking_dataset_logic(mock_load_items, mock_build_positives):
    """
    Verify that the dataset builder correctly mixes positives and negatives with multiple labels.
    """
    # 1. Mock Positive Interactions (User 1 clicked Item A)
    df_pos = pd.DataFrame({
        "user_id": ["u1"],
        "item_id": ["i_A"],
        "interaction_type": ["click"], # Added missing column
        "user_embedding": ["[0.1, 0.1]"],
        "age": [25],
        "gender": ["male"],
        "region": ["US"],
        "visits": [10],
        "pref_cat": ["Tech"],
        "subscription": ["free"],
        "device": ["mobile"],
        "item_embedding": ["[0.9, 0.9]"],
        "category": ["Tech"],
        "lang": ["en"],
        "title": ["Title A"],
        "publish_date": [1600000000],
        "history": [[""] * 10]
    })
    mock_build_positives.return_value = df_pos
    
    # 2. Mock Item Catalog (Items A, B, C ... Z)
    df_items = pd.DataFrame({
        "item_id": [f"i_{i}" for i in range(100)],
        "category": ["Tech"] * 100,
        "lang": ["en"] * 100,
        "title": [f"Title {i}" for i in range(100)],
        "publish_date": [1600000000] * 100,
        "item_embedding": ["[0.9, 0.9]"] * 100
    })
    mock_load_items.return_value = df_items
    
    # 3. Build Dataset with ratio 1:2 (1 pos, 2 negs)
    ds = build_ranking_dataset(negatives_per_positive=2, batch_size=10)
    
    # 4. Iterate and Check
    iterator = iter(ds)
    batch_features, batch_labels = next(iterator)
    
    # Check Batch Size logic
    assert len(batch_labels["click_label"]) == 3
    
    # Check labels
    click_labels = batch_labels["click_label"].numpy()
    assert np.sum(click_labels == 1.0) == 1
    assert np.sum(click_labels == 0.0) == 2
    
    assert "read_label" in batch_labels
    assert "share_label" in batch_labels
    
    # Check features existence
    assert "user_embedding" in batch_features
    assert "item_embedding" in batch_features

