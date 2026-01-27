import pytest
import tensorflow as tf
import numpy as np
import sys
import os
from unittest.mock import MagicMock

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.user_model import UserModel
from models.item_model import ItemModel

@pytest.fixture
def mock_vocabularies():
    return {
        "gender": ["male", "female", "other"],
        "region": ["US", "UK", "CA"],
        "pref_cat": ["Tech", "Health", "Sports"],
        "subscription": ["free", "premium"],
        "device": ["mobile", "pc"],
        "category": ["Tech", "Health", "Sports"],
        "lang": ["en", "fr", "de"],
        "item_id": ["item_1", "item_2"]
    }

def test_user_model_shape(mock_vocabularies):
    model = UserModel(mock_vocabularies)
    
    inputs = {
        "user_embedding": tf.random.normal((2, 384)),
        "age": tf.constant([25, 30], dtype=tf.int32),
        "visits": tf.constant([10, 5], dtype=tf.int32),
        "gender": tf.constant(["male", "female"], dtype=tf.string),
        "region": tf.constant(["US", "UK"], dtype=tf.string),
        "pref_cat": tf.constant(["Tech", "Health"], dtype=tf.string),
        "subscription": tf.constant(["free", "premium"], dtype=tf.string),
        "device": tf.constant(["mobile", "pc"], dtype=tf.string),
        "history": tf.constant([["item_1"]*10, ["item_2"]*10], dtype=tf.string)
    }
    
    output = model(inputs)
    assert output.shape == (2, 128)

def test_item_model_shape(mock_vocabularies):
    model = ItemModel(mock_vocabularies)

    inputs = {
        "item_embedding": tf.random.normal((2, 384)),
        "category": tf.constant(["Tech", "Health"], dtype=tf.string),
        "lang": tf.constant(["en", "fr"], dtype=tf.string),
        "publish_date": tf.constant([1600000000, 1610000000], dtype=tf.int64)
    }

    output = model(inputs)
    assert output.shape == (2, 128)

def test_retrieval_model_logic(mock_vocabularies):
    from models.retrieval_model import RetrievalModel
    user_model = UserModel(mock_vocabularies)
    item_model = ItemModel(mock_vocabularies)

    mock_task = MagicMock()
    mock_task.return_value = tf.constant(0.5) 
    model = RetrievalModel(user_model, item_model, mock_task)
    inputs = {
        "user_embedding": tf.random.normal((2, 384)),
        "age": tf.constant([25, 30], dtype=tf.int32),
        "visits": tf.constant([10, 5], dtype=tf.int32),
        "gender": tf.constant(["male", "female"], dtype=tf.string),
        "region": tf.constant(["US", "UK"], dtype=tf.string),
        "pref_cat": tf.constant(["Tech", "Health"], dtype=tf.string),
        "subscription": tf.constant(["free", "premium"], dtype=tf.string),
        "device": tf.constant(["mobile", "pc"], dtype=tf.string),
        "history": tf.constant([["item_1"]*10, ["item_2"]*10], dtype=tf.string),
        "item_embedding": tf.random.normal((2, 384)),
        "category": tf.constant(["Tech", "Health"], dtype=tf.string),
        "lang": tf.constant(["en", "fr"], dtype=tf.string),
        "publish_date": tf.constant([1600000000, 1610000000], dtype=tf.int64)
    }

    loss = model.compute_loss(inputs)
    assert loss == 0.5
    mock_task.assert_called_once()
