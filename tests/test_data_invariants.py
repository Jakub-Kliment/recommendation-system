import pytest
import tensorflow as tf
import numpy as np
from hypothesis import given, strategies as st
from data_pipeline.serialize_tfrecords import create_retrieval_example

def test_serialization_deserialization_integrity():
    """Verify that a serialized example matches its original features."""
    row = {
        "user_id": "user_123",
        "age": 25,
        "gender": "male",
        "region": "US",
        "visits": 10,
        "pref_cat": "Tech",
        "subscription": "free",
        "device": "mobile",
        "user_embedding": np.random.rand(384).astype(np.float32).tolist(),
                    "history": ["item1", "item2"] + [""] * 8,
                    "item_id": "item_456",
                    "action_time": 1600000500,
                    "category": "Tech",        "title": "Integration Target",
        "lang": "en",
        "publish_date": 1600000000,
        "item_embedding": np.random.rand(384).astype(np.float32).tolist()
    }
    
    example = create_retrieval_example(row)
    serialized = example.SerializeToString()
    
    parsed = tf.train.Example.FromString(serialized)
    features = parsed.features.feature
    
    assert features["user_id"].bytes_list.value[0].decode() == "user_123"
    assert features["age"].int64_list.value[0] == 25
    assert np.allclose(features["user_embedding"].float_list.value, row["user_embedding"])
    assert features["history"].bytes_list.value[0].decode() == "item1"

@given(
    user_id=st.text(min_size=1, max_size=50, alphabet=st.characters(blacklist_categories=("Cc", "Cs"))),
    age=st.integers(min_value=0, max_value=120),
    visits=st.integers(min_value=0, max_value=1000000)
)
def test_serialization_fuzzing(user_id, age, visits):
    """Ensure serialization doesn't crash on various string/int inputs."""
    row = {
        "user_id": user_id,
        "age": age,
        "gender": "m",
        "region": "US",
        "visits": visits,
        "pref_cat": "T",
        "subscription": "f",
        "device": "p",
        "user_embedding": [0.1] * 384,
        "history": [""] * 10,
        "item_id": "item_1",
        "action_time": 1600000000,
        "category": "C",
        "title": "T",
        "lang": "en",
        "publish_date": 0,
        "item_embedding": [0.1] * 384
    }
    example = create_retrieval_example(row)
    assert isinstance(example, tf.train.Example)
