import pytest
import pandas as pd
import numpy as np
import tensorflow as tf
from unittest.mock import patch
import sys
import os

# Ensure project root is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_pipeline.build_dataset import build_training_dataframe, build_tf_dataset

@pytest.fixture
def mock_data():
    # Users
    users_df = pd.DataFrame({
        "user_id": ["user_1", "user_2"],
        "user_embedding": [np.zeros(384), np.zeros(384)],
        "age": [25, 30],
        "created_at": pd.to_datetime(["2023-01-01", "2023-01-02"])
    })
    
    # Items
    items_df = pd.DataFrame({
        "item_id": ["item_101", "item_102"],
        "item_embedding": [np.zeros(384), np.zeros(384)],
        "category": ["Tech", "Health"],
        "publish_date": pd.to_datetime(["2023-01-01", "2023-01-02"])
    })
    
    # Interactions
    interactions_df = pd.DataFrame({
        "user_id": ["user_1", "user_1", "user_2"],
        "item_id": ["item_101", "item_102", "item_101"],
        "interaction_type": ["click", "view", "click"],
        "action_time": pd.to_datetime(["2023-01-03", "2023-01-04", "2023-01-05"]),
        "duration": [pd.Timedelta(seconds=10), pd.Timedelta(seconds=20), pd.Timedelta(seconds=30)]
    })
    
    return users_df, items_df, interactions_df

@patch("data_pipeline.build_dataset.load_interactions")
@patch("data_pipeline.build_dataset.load_items")
@patch("data_pipeline.build_dataset.load_users")
def test_build_training_dataframe(mock_load_users, mock_load_items, mock_load_interactions, mock_data):
    users, items, interactions = mock_data
    mock_load_users.return_value = users
    mock_load_items.return_value = items
    mock_load_interactions.return_value = interactions
    
    df = build_training_dataframe()
    
    # Check merge size: 3 interactions, all valid IDs
    assert len(df) == 3
    
    # Check columns exist
    assert "user_embedding" in df.columns
    assert "item_embedding" in df.columns
    assert "age" in df.columns
    assert "category" in df.columns
    
    # Check datetime conversion to int (timestamp)
    # The code divides by 10**9, so it should be roughly unix timestamp
    assert pd.api.types.is_integer_dtype(df["created_at"])
    assert pd.api.types.is_integer_dtype(df["action_time"])
    
    # Check duration conversion
    assert pd.api.types.is_integer_dtype(df["duration"])
    assert df["duration"].iloc[0] == 10

@patch("data_pipeline.build_dataset.load_interactions")
@patch("data_pipeline.build_dataset.load_items")
@patch("data_pipeline.build_dataset.load_users")
def test_build_tf_dataset(mock_load_users, mock_load_items, mock_load_interactions, mock_data):
    users, items, interactions = mock_data
    mock_load_users.return_value = users
    mock_load_items.return_value = items
    mock_load_interactions.return_value = interactions
    
    batch_size = 2
    ds = build_tf_dataset(batch_size=batch_size, shuffle=False)
    
    # Check if it is a dataset
    assert isinstance(ds, tf.data.Dataset)
    
    # Take one batch
    batch = next(iter(ds))
    features, label = batch
    
    # Check batch size
    # 3 items total, batch size 2 -> first batch has 2
    assert label.shape[0] == 2
    
    # Check feature keys
    assert "user_embedding" in features
    assert "item_embedding" in features
    assert "age" in features
    
    # Check shapes
    assert features["user_embedding"].shape == (2, 384)
    assert features["item_embedding"].shape == (2, 384)
