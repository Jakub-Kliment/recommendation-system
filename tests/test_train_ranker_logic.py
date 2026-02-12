import pytest
from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.train_ranker import train_ranker

@patch("scripts.train_ranker.os.makedirs")
@patch("scripts.train_ranker.tf")
@patch("scripts.train_ranker.RankingModel")
@patch("scripts.train_ranker.UserModel")
@patch("scripts.train_ranker.ItemModel")
@patch("scripts.train_ranker.build_ranking_dataset_from_tfrecords")
@patch("builtins.open", new_callable=MagicMock)
def test_train_ranker_logic(mock_open, mock_build_ds, mock_item_model, mock_user_model, mock_ranking_model, mock_tf, mock_makedirs):
    # 1. Mock Metadata
    mock_file = mock_open.return_value.__enter__.return_value
    import json
    metadata = {
        "vocabularies": {"gender": ["m"], "region": ["US"], "pref_cat": ["T"], "subscription": ["f"], "device": ["p"], "category": ["T"], "lang": ["e"], "item_id": ["1"]},
        "stats": {"age": {"mean": 20, "variance": 5}, "visits": {"mean": 10, "variance": 2}, "publish_date": {"mean": 1600000000, "variance": 1000}}
    }
    mock_file.read.return_value = json.dumps(metadata)
    
    mock_ds = MagicMock()
    mock_ds.unbatch.return_value.enumerate.return_value.filter.return_value.map.return_value.batch.return_value = mock_ds
    mock_build_ds.return_value = mock_ds
    
    mock_ranking_instance = MagicMock()
    mock_ranking_model.return_value = mock_ranking_instance
    
    train_ranker()
    
    mock_build_ds.assert_called_once()
    assert "item_id" in mock_user_model.call_args[1]['vocabularies']
    
    mock_ranking_instance.fit.assert_called_once()
    mock_tf.saved_model.save.assert_called_once()
