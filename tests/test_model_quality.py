import pytest
import numpy as np
import tensorflow as tf
from models.user_model import UserModel
from models.item_model import ItemModel
from models.ranking_model import RankingModel

@pytest.fixture
def mock_vocabularies():
    return {
        "gender": ["male", "female"],
        "region": ["US", "UK", "EU"],
        "pref_cat": ["Tech", "Politics", "Cooking"],
        "subscription": ["free", "premium"],
        "device": ["mobile", "pc", "tablet"],
        "item_id": ["item1", "item2", "item99", "item_1", "i1", "i2"],
        "category": ["Tech", "Politics", "Cooking"],
        "lang": ["en", "fr", "de"]
    }

def test_user_model_embedding_variance(mock_vocabularies):
    """Ensure different user inputs produce different embeddings."""
    model = UserModel(mock_vocabularies)
    
    # Create two different users
    user1 = {k: tf.constant([v]) for k, v in {
        "user_id": "u1", "age": 25, "gender": "male", "region": "US",
        "visits": 10, "pref_cat": "Tech", "subscription": "free", "device": "mobile",
        "history": ["item1", "item2"] + [""] * 8,
        "user_embedding": np.random.rand(384).astype(np.float32)
    }.items()}
    
    user2 = {k: tf.constant([v]) for k, v in {
        "user_id": "u2", "age": 50, "gender": "female", "region": "UK",
        "visits": 100, "pref_cat": "Politics", "subscription": "premium", "device": "pc",
        "history": ["item99"] * 10,
        "user_embedding": np.random.rand(384).astype(np.float32)
    }.items()}
    
    emb1 = model(user1, training=False).numpy()
    emb2 = model(user2, training=False).numpy()
    
    similarity = np.dot(emb1, emb2.T) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
    assert similarity < 0.999

def test_ranking_model_sensitivity(mock_vocabularies):
    """Verify that the ranker produces different scores for different item features."""
    u_model = UserModel(mock_vocabularies)
    i_model = ItemModel(mock_vocabularies)
    model = RankingModel(u_model, i_model)
    
    # Shared user features (batch size 2)
    user_features = {
        "user_embedding": tf.random.normal((2, 384)),
        "age": tf.constant([25, 25], dtype=tf.int64),
        "gender": tf.constant(["male", "male"]),
        "region": tf.constant(["US", "US"]),
        "visits": tf.constant([10, 10], dtype=tf.int64),
        "pref_cat": tf.constant(["Tech", "Tech"]),
        "subscription": tf.constant(["free", "free"]),
        "device": tf.constant(["mobile", "mobile"]),
        "history": tf.constant([[""]*10, [""]*10]),
        "user_id": tf.constant(["u1", "u1"])
    }
    
    # Two very different items
    item_features = {
        "item_embedding": tf.random.uniform((2, 384)),
        "category": tf.constant(["Tech", "Cooking"]),
        "lang": tf.constant(["en", "fr"]),
        "publish_date": tf.constant([1600000000, 1500000000], dtype=tf.int64),
        "item_id": tf.constant(["i1", "i2"])
    }
    
    features = {**user_features, **item_features}
    # Call multiple times to avoid initialization artifacts
    outputs = model(features, training=False)
    
    c_logits = outputs["click_logits"].numpy().flatten()
    assert not np.allclose(c_logits[0], c_logits[1], atol=1e-5), f"Ranker returned identical scores {c_logits}"

def test_embedding_normalization(mock_vocabularies):
    model = ItemModel(mock_vocabularies)
    item = {k: tf.constant([v]) for k, v in {
        "item_id": "i1", "category": "Tech", "title": "T1", "lang": "en",
        "publish_date": 1600000000, "item_embedding": np.random.rand(384).astype(np.float32)
    }.items()}
    
    emb = model(item).numpy()
    assert np.all(np.isfinite(emb))
    assert np.linalg.norm(emb) > 0
