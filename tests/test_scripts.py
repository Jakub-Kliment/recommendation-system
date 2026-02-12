import pytest
import pandas as pd
import numpy as np
import tensorflow as tf
from unittest.mock import MagicMock, patch
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.index_items import index_items
from scripts.train import train

@patch("scripts.index_items.get_db_cursor")
@patch("scripts.index_items.load_items")
@patch("scripts.index_items.tf.saved_model.load")
def test_index_items_success(mock_tf_load, mock_load_items, mock_get_db_cursor):
    # 1. Mock Data Loading
    items_df = pd.DataFrame({
        "item_id": ["item_101", "item_102"],
        "item_embedding": [np.zeros(384), np.zeros(384)],
        "category": ["Tech", "Health"],
        "lang": ["en", "fr"],
        "title": ["Title 1", "Title 2"],
        "publish_date": [1600000000, 1610000000]
    })
    mock_load_items.return_value = items_df

    # 2. Mock Model Loading & Inference
    mock_model = MagicMock()
    mock_output = tf.ones((2, 128)) 
    mock_model.return_value = mock_output
    
    mock_signature = MagicMock()
    mock_signature.return_value = {"output_0": mock_output}
    mock_model.signatures = {"serving_default": mock_signature}
    
    mock_tf_load.return_value = mock_model

    # 3. Mock Database Context Manager
    mock_cursor = MagicMock()
    mock_get_db_cursor.return_value.__enter__.return_value = mock_cursor

    # 4. Run the script function
    index_items()

    # 5. Assertions
    mock_tf_load.assert_called_once()
    
    # Check SQL Updates
    assert mock_cursor.execute.call_count == 2
    
    sql_call_1 = mock_cursor.execute.call_args_list[0]
    sql_query = sql_call_1[0][0]
    sql_params = sql_call_1[0][1]
    
    assert "UPDATE Items SET item_retrieval_embedding" in sql_query
    assert sql_params[1] == "item_101"
    assert str([1.0]*128) in sql_params[0]

@patch("scripts.index_items.tf.saved_model.load")
def test_index_items_model_load_fail(mock_tf_load, capsys):
    mock_tf_load.side_effect = Exception("Model file missing")
    
    index_items()
    
    captured = capsys.readouterr()
    assert "Error loading model" in captured.out

@patch("scripts.train.tf.saved_model.save")
@patch("scripts.train.RetrievalModel")
@patch("scripts.train.load_items")
@patch("scripts.train.build_retrieval_dataset_from_tfrecords")
@patch("builtins.open", new_callable=MagicMock)
def test_train_script_flow(mock_open, mock_build_ds, mock_load_items, mock_retrieval_model, mock_save):
    # 1. Mock Metadata
    mock_file = mock_open.return_value.__enter__.return_value
    import json
    metadata = {
        "vocabularies": {"gender": ["m"], "region": ["US"], "pref_cat": ["T"], "subscription": ["f"], "device": ["p"], "category": ["T"], "lang": ["e"], "item_id": ["1"]},
        "stats": {"age": {"mean": 20, "variance": 5}, "visits": {"mean": 10, "variance": 2}, "publish_date": {"mean": 1600000000, "variance": 1000}}
    }
    mock_file.read.return_value = json.dumps(metadata)
    
    # Mock Datasets
    mock_train_ds = MagicMock()
    mock_build_ds.return_value = mock_train_ds
    
    items_df = pd.DataFrame({
        "item_id": ["item_1"],
        "category": ["Tech"],
        "lang": ["en"],
        "item_embedding": [np.zeros(384)],
        "title": ["Test"],
        "publish_date": [1600000000]
    })
    mock_load_items.return_value = items_df

    # 2. Mock Model
    mock_model_instance = MagicMock()
    mock_retrieval_model.return_value = mock_model_instance

    # 3. Run Train
    train()

    # 4. Assertions
    mock_build_ds.assert_called_once()
    mock_model_instance.compile.assert_called_once()
    mock_model_instance.fit.assert_called_once()
    assert mock_save.call_count == 2

from scripts.scheduler import run_training, run_indexing

@patch("scripts.scheduler.subprocess.run")
def test_scheduler_jobs(mock_subprocess):
    # Test Training Job Success
    mock_subprocess.return_value.returncode = 0
    mock_subprocess.return_value.stdout = "Success"
    
    run_training()
    mock_subprocess.assert_called()
    assert "train.py" in mock_subprocess.call_args[0][0][1]
    
    # Test Indexing Job Failure
    mock_subprocess.reset_mock()
    mock_subprocess.return_value.returncode = 1
    mock_subprocess.return_value.stderr = "Error"
    
    run_indexing()
    mock_subprocess.assert_called()
    assert "index_items.py" in mock_subprocess.call_args[0][0][1]
