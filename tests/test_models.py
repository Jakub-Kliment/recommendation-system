import pytest
import tensorflow as tf
import numpy as np
import sys
import os

# Ensure project root is in path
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
        "lang": ["en", "fr", "de"]
    }

def test_user_model_shape(mock_vocabularies):
    model = UserModel(mock_vocabularies)
    
    # Create dummy input batch of size 2
    inputs = {
        "user_embedding": tf.random.normal((2, 384)),
        "age": tf.constant([25, 30], dtype=tf.int32),
        "visits": tf.constant([10, 5], dtype=tf.int32),
        "gender": tf.constant(["male", "female"], dtype=tf.string),
        "region": tf.constant(["US", "UK"], dtype=tf.string),
        "pref_cat": tf.constant(["Tech", "Health"], dtype=tf.string),
        "subscription": tf.constant(["free", "premium"], dtype=tf.string),
        "device": tf.constant(["mobile", "pc"], dtype=tf.string),
    }
    
    # Initialize/Adapt numerical layers (usually done in training, but needed for call to work if using normalization)
    # The model uses Normalization layers which need 'adapt' or valid weights. 
    # Calling them on data should be fine if they are initialized.
    # Actually, UserModel.adapt_numerical_features calls .adapt()
    # Let's mock a DF or just call adapt manually if needed. 
    # The layers default to mean=0, var=1 if not adapted.
    
    output = model(inputs)
    
    # Expected output: (Batch Size, 128)
    assert output.shape == (2, 128)

def test_item_model_shape(mock_vocabularies):
    model = ItemModel(mock_vocabularies)
    
    inputs = {
        "item_embedding": tf.random.normal((2, 384)),
        "category": tf.constant(["Tech", "Health"], dtype=tf.string),
        "lang": tf.constant(["en", "fr"], dtype=tf.string),
    }
    
    output = model(inputs)
    
    assert output.shape == (2, 128)
