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
    Verify that the Ranking Model accepts User+Item features and outputs a single score.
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
    scores = ranker(inputs)
    
    # Assertions
    assert scores.shape == (batch_size, 1) # Should be (Batch, 1) logits
    assert scores.dtype == tf.float32

@patch("data_pipeline.build_ranking_dataset.build_training_dataframe")
@patch("data_pipeline.build_ranking_dataset.load_items")
def test_build_ranking_dataset_logic(mock_load_items, mock_build_positives):
    """
    Verify that the dataset builder correctly mixes positives and negatives.
    """
    # 1. Mock Positive Interactions (User 1 clicked Item A)
    df_pos = pd.DataFrame({
        "user_id": ["u1"],
        "item_id": ["i_A"],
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
    
    # 2. Mock Item Catalog (Items A, B, C)
    df_items = pd.DataFrame({
        "item_id": ["i_A", "i_B", "i_C"],
        "category": ["Tech", "Health", "Sports"],
        "lang": ["en", "en", "en"],
        "title": ["Title A", "Title B", "Title C"],
        "publish_date": [1600000000, 1600000000, 1600000000],
        "item_embedding": ["[0.9, 0.9]", "[0.8, 0.8]", "[0.7, 0.7]"]
    })
    mock_load_items.return_value = df_items
    
    # 3. Build Dataset with ratio 1:2 (1 pos, 2 negs)
    # Total rows should be 1 + 2 = 3
    ds = build_ranking_dataset(negatives_per_positive=2, batch_size=10)
    
    # 4. Iterate and Check
    iterator = iter(ds)
    batch = next(iterator)
    
    # Check Batch Size logic
    # The batch contains dict of tensors
    # 'label' should be present
    labels = batch["label"].numpy()
    
    assert len(labels) == 3 # 1 positive + 2 negatives
    
    # Check that we have exactly one positive (1.0) and two negatives (0.0)
    assert np.sum(labels == 1.0) == 1
    assert np.sum(labels == 0.0) == 2
    
    # Check features existence
    assert "user_embedding" in batch
    assert "item_embedding" in batch
    assert batch["user_embedding"].shape[1] == 2 # Matches mock data dimension
