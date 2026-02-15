import pytest
import os
import sys
import pandas as pd
import numpy as np
import tensorflow as tf
import json
from unittest.mock import patch, MagicMock
from contextlib import contextmanager

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_pipeline.serialize_tfrecords import serialize_data

@contextmanager
def mock_db_cursor_cm():
    mock_cursor = MagicMock()
    # Mock return values for metadata queries
    # Vocabs: gender, region, pref_cat, subscription, device, category, lang, item_id
    mock_cursor.fetchall.side_effect = [
        [("male",), ("female",)], # gender
        [("US",)], # region
        [("Tech",)], # pref_cat
        [("free",)], # subscription
        [("phone",)], # device
        [("Tech",)], # category
        [("en",)], # lang
        [("i1",), ("i2",)] # item_id
    ]
    # Stats: age, visits, publish_date
    mock_cursor.fetchone.side_effect = [
        (25.0, 0.0), # age
        (5.0, 0.0),  # visits
        (1600000000.0, 0.0) # publish_date
    ]
    yield mock_cursor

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
        "user_embedding": [np.random.rand(128).astype(np.float32)]
    })
    
    mock_items = pd.DataFrame({
        "item_id": ["i1", "i2"],
        "category": ["Tech", "Science"],
        "title": ["Title 1", "Title 2"],
        "publish_date": [pd.Timestamp(1600000000, unit='s'), pd.Timestamp(1600000000, unit='s')],
        "last_modification": [1600000000, 1600000000],
        "lang": ["en", "en"],
        "item_embedding": [np.random.rand(384).astype(np.float32), np.random.rand(384).astype(np.float32)],
        "item_tags_embedding": [np.zeros(384), np.zeros(384)]
    })
    
    # This matches the SQL result format
    mock_merged_chunk = pd.DataFrame({
        "user_id": ["u1"],
        "item_id": ["i1"],
        "interaction_type": ["click"],
        "action_time": [1600000500],
        "age": [25],
        "gender": ["male"],
        "region": ["US"],
        "visits": [5],
        "pref_cat": ["Tech"],
        "subscription": ["free"],
        "device": ["phone"],
        "user_embedding": ["[" + ",".join(["0.1"]*128) + "]"],
        "category": ["Tech"],
        "lang": ["en"],
        "title": ["Title 1"],
        "publish_date": [1600000000],
        "item_embedding": ["[" + ",".join(["0.2"]*384) + "]"]
    })

    # 2. Path overrides
    output_dir = str(tmp_path / "data/processed")
    os.makedirs(output_dir, exist_ok=True)
    
    retrieval_path = str(tmp_path / "retrieval.tfrecord")
    ranking_path = str(tmp_path / "ranking.tfrecord")
    metadata_path = str(tmp_path / "metadata.json")

    # Save original join to avoid recursion
    original_join = os.path.join
    def side_effect_join(a, b):
        if b == "metadata.json": return metadata_path
        if b == "retrieval.tfrecord": return retrieval_path
        if b == "ranking.tfrecord": return ranking_path
        return original_join(a, b)

    with patch("data_pipeline.serialize_tfrecords.load_users", return_value=mock_users), \
         patch("data_pipeline.serialize_tfrecords.load_items", return_value=mock_items), \
         patch("data_pipeline.serialize_tfrecords.run_quality_check", return_value=True), \
         patch("data_pipeline.serialize_tfrecords.get_db_cursor", side_effect=mock_db_cursor_cm), \
         patch("data_pipeline.serialize_tfrecords.query_stream", return_value=[mock_merged_chunk]), \
         patch("os.path.join", side_effect=side_effect_join):
        
        with patch("data_pipeline.serialize_tfrecords.os.makedirs"):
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
        assert len(feat['user_embedding'].float_list.value) == 128
