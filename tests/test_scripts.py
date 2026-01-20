import pytest
import pandas as pd
import numpy as np
import tensorflow as tf
from unittest.mock import MagicMock, patch
import sys
import os

# Ensure project root is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.index_items import index_items
from scripts.train import train

# ----------------------------------------------------------------------------
# Test Indexing Script
# ----------------------------------------------------------------------------

@patch("scripts.index_items.get_connection")
@patch("scripts.index_items.load_items")
@patch("scripts.index_items.tf.saved_model.load")
def test_index_items_success(mock_tf_load, mock_load_items, mock_get_connection):
    # 1. Mock Data Loading
    items_df = pd.DataFrame({
        "item_id": ["item_101", "item_102"],
        "item_embedding": [np.zeros(384), np.zeros(384)],
        "category": ["Tech", "Health"],
        "lang": ["en", "fr"],
        "title": ["Title 1", "Title 2"]
    })
    mock_load_items.return_value = items_df

    # 2. Mock Model Loading & Inference
    mock_model = MagicMock()
    # Output of model(inputs) -> Tensor of shape (Batch, 128)
    # We'll return all ones for simplicity
    mock_output = tf.ones((2, 128)) 
    mock_model.return_value = mock_output
    
    # Also mock the signature path (fallback) just in case
    mock_signature = MagicMock()
    mock_signature.return_value = {"output_0": mock_output}
    mock_model.signatures = {"serving_default": mock_signature}
    
    mock_tf_load.return_value = mock_model

    # 3. Mock Database
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_get_connection.return_value = mock_conn
    mock_conn.cursor.return_value = mock_cursor

    # 4. Run the script function
    index_items()

    # 5. Assertions
    # Check model was loaded
    mock_tf_load.assert_called_once()
    
    # Check SQL Updates
    # We have 2 items, so we expect 2 execute calls for UPDATE
    assert mock_cursor.execute.call_count == 2
    
    # Verify content of the SQL call
    # call_args_list[0] -> Call(args, kwargs) -> args[0] is SQL, args[1] is params
    sql_call_1 = mock_cursor.execute.call_args_list[0]
    sql_query = sql_call_1[0][0]
    sql_params = sql_call_1[0][1]
    
    assert "UPDATE Items SET item_retrieval_embedding" in sql_query
    assert sql_params[1] == "item_101" # Item ID
    # The embedding string should represent the vector of ones
    assert str([1.0]*128) in sql_params[0] 

    # Check commit was called
    mock_conn.commit.assert_called()

@patch("scripts.index_items.tf.saved_model.load")
def test_index_items_model_load_fail(mock_tf_load, capsys):
    mock_tf_load.side_effect = Exception("Model file missing")
    
    index_items()
    
    captured = capsys.readouterr()
    assert "Error loading model" in captured.out

# ----------------------------------------------------------------------------
# Test Training Script
# ----------------------------------------------------------------------------

@patch("scripts.train.tf.saved_model.save")
@patch("scripts.train.RetrievalModel")
@patch("scripts.train.load_items")
@patch("scripts.train.build_tf_dataset")
@patch("scripts.train.build_training_dataframe")
def test_train_script_flow(mock_build_df, mock_build_ds, mock_load_items, mock_retrieval_model, mock_save):
    # 1. Mock Data Generation
    # train_df for vocabulary extraction
    train_df = pd.DataFrame({
        "gender": ["male"], "region": ["US"], "pref_cat": ["Tech"], 
        "subscription": ["free"], "device": ["mobile"],
        "category": ["Tech"], "lang": ["en"],
        "age": [25], "visits": [10]
    })
    mock_build_df.return_value = train_df
    
    # Mock Datasets
    mock_train_ds = MagicMock()
    mock_build_ds.return_value = mock_train_ds
    
    items_df = pd.DataFrame({
        "item_id": ["item_1"],
        "category": ["Tech"],
        "lang": ["en"],
        "item_embedding": [np.zeros(384)],
        "title": ["Test"]
    })
    mock_load_items.return_value = items_df

    # 2. Mock Model
    mock_model_instance = MagicMock()
    mock_retrieval_model.return_value = mock_model_instance

    # 3. Run Train
    train()

    # 4. Assertions
    # Data pipeline called
    mock_build_df.assert_called_once()
    mock_build_ds.assert_called_once()
    
    # Model compiled and fit
    mock_model_instance.compile.assert_called_once()
    mock_model_instance.fit.assert_called_once()
    
    # Model Saved (User and Item towers)
    assert mock_save.call_count == 2
