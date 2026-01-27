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
@patch("scripts.train_ranker.build_ranking_dataset")
@patch("scripts.train_ranker.build_training_dataframe")
def test_train_ranker_logic(mock_build_df, mock_build_ds, mock_item_model, mock_user_model, mock_ranking_model, mock_tf, mock_makedirs):
    train_df = pd.DataFrame({
        "item_id": ["item_1"],
        "gender": ["male"], "region": ["US"], "pref_cat": ["Tech"],
        "subscription": ["free"], "device": ["mobile"],
        "category": ["Tech"], "lang": ["en"],
        "age": [25], "visits": [10]
    })
    mock_build_df.return_value = train_df
    
    mock_ds = MagicMock()
    mock_ds.unbatch.return_value.enumerate.return_value.filter.return_value.map.return_value.batch.return_value = mock_ds
    mock_build_ds.return_value = mock_ds
    
    mock_ranking_instance = MagicMock()
    mock_ranking_model.return_value = mock_ranking_instance
    
    train_ranker()
    
    mock_build_df.assert_called_once()
    mock_build_ds.assert_called_once()
    
    assert "item_id" in mock_user_model.call_args[1]['vocabularies']
    
    mock_ranking_instance.fit.assert_called_once()
    mock_makedirs.assert_called_once()
    mock_tf.saved_model.save.assert_called_once()
