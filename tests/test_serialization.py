import pytest
import os
import sys
import pandas as pd
import numpy as np
import tensorflow as tf
import json
from unittest.mock import patch, MagicMock

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_pipeline.serialize_tfrecords import serialize_data

def test_serialize_data_full_flow(tmp_path):
    """Verify the entire serialization pipeline from DB mocks to TFRecords."""
    
    # 1. Prepare Mock Data
    mock_users = pd.DataFrame({
        "user_id": ["u1"],
        "age": [25],
        "gender": ["male"],
        "region": ["US"],
        "visits": [5],
        "pref_cat": ["Tech"],
        "subscription": ["free"],
        "created_at": [1600000000],
        "last_visit": [1600000000],
        "device": ["phone"],
        "user_embedding": [np.random.rand(384).astype(np.float32)]
    })
    
    mock_items = pd.DataFrame({
        "item_id": ["i1", "i2"],
        "category": ["Tech", "Science"],
        "title": ["Title 1", "Title 2"],
        "publish_date": [1600000000, 1600000000],
        "last_modification": [1600000000, 1600000000],
        "lang": ["en", "en"],
        "item_embedding": [np.random.rand(384).astype(np.float32), np.random.rand(384).astype(np.float32)],
        "item_tags_embedding": [np.zeros(384), np.zeros(384)]
    })
    
    mock_interactions = pd.DataFrame({
        "interaction_id": [1],
        "user_id": ["u1"],
        "item_id": ["i1"],
        "interaction_type": ["click"],
        "action_time": [1600000500],
        "duration": [pd.Timedelta(seconds=10)],
        "interaction_embedding": [None]
    })

    # 2. Path overrides
    # We need to point the output to our tmp_path
    output_dir = str(tmp_path / "data/processed")
    os.makedirs(output_dir, exist_ok=True)

    with patch("data_pipeline.serialize_tfrecords.load_users", return_value=mock_users), \
         patch("data_pipeline.serialize_tfrecords.load_items", return_value=mock_items), \
         patch("data_pipeline.serialize_tfrecords.load_interactions", return_value=mock_interactions), \
         patch("os.path.join", side_effect=lambda *args: output_dir if "data/processed" in str(args) else os.path.join(*args)):
        
        # We need a more targeted patch for the output path in serialize_data
        # but let's try simple first if we can mock the dir creation
        with patch("data_pipeline.serialize_tfrecords.os.makedirs"):
             # We actually want it to write to tmp_path, so let's mock the final paths
             retrieval_path = str(tmp_path / "retrieval.tfrecord")
             ranking_path = str(tmp_path / "ranking.tfrecord")
             metadata_path = str(tmp_path / "metadata.json")
             
             with patch("data_pipeline.serialize_tfrecords.os.path.join") as mock_path:
                 mock_path.side_effect = [
                     "/unused", # output_dir join
                     metadata_path,
                     retrieval_path,
                     ranking_path
                 ]
                 
                 serialize_data()

    # 3. Assertions
    assert os.path.exists(metadata_path)
    assert os.path.exists(retrieval_path)
    assert os.path.exists(ranking_path)
    
    # Verify Metadata
    with open(metadata_path, "r") as f:
        meta = json.load(f)
        assert "vocabularies" in meta
        assert "stats" in meta
        assert "gender" in meta["vocabularies"]
        assert meta["stats"]["age"]["mean"] == 25.0

    # Verify TFRecord Content
    raw_dataset = tf.data.TFRecordDataset(retrieval_path)
    for raw_record in raw_dataset.take(1):
        example = tf.train.Example()
        example.ParseFromString(raw_record.numpy())
        feat = example.features.feature
        assert feat['user_id'].bytes_list.value[0] == b'u1'
        assert feat['item_id'].bytes_list.value[0] == b'i1'
        assert len(feat['user_embedding'].float_list.value) == 384
