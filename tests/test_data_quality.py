import pytest
import pandas as pd
from data_pipeline.data_quality import validate_users, validate_items, validate_interactions

def test_validate_users_success():
    df = pd.DataFrame({
        "user_id": ["u1", "u2"],
        "age": [25, 50],
        "gender": ["male", "female"],
        "pref_cat": ["Tech", "Politics"]
    })
    assert validate_users(df) is True

def test_validate_users_invalid_age():
    df = pd.DataFrame({
        "user_id": ["u1"],
        "age": [150], # Invalid age
        "gender": ["male"],
        "pref_cat": ["Tech"]
    })
    assert validate_users(df) is False

def test_validate_users_invalid_gender():
    df = pd.DataFrame({
        "user_id": ["u1"],
        "age": [25],
        "gender": ["alien"], # Invalid gender
        "pref_cat": ["Tech"]
    })
    assert validate_users(df) is False

def test_validate_items_duplicate_id():
    df = pd.DataFrame({
        "item_id": ["i1", "i1"], # Duplicate
        "category": ["Tech", "Tech"]
    })
    assert validate_items(df) is False

def test_validate_interactions_invalid_type():
    df = pd.DataFrame({
        "user_id": ["u1"],
        "item_id": ["i1"],
        "interaction_type": ["telepathy"] # Invalid
    })
    assert validate_interactions(df) is False
