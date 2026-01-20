import pytest
import sys
import os
import pandas as pd
import numpy as np

# Ensure project root is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_pipeline.load_users import load_users
from data_pipeline.load_items import load_items
from data_pipeline.load_interactions import load_interactions

def test_load_users(seed_data):
    df = load_users()
    
    # Check if the dataframe contains our test user (user_9999)
    test_user = df[df["user_id"] == "user_9999"]
    assert not test_user.empty
    
    # Verify columns and types
    assert "user_embedding" in df.columns
    # Check that embedding was parsed correctly (it should be a numpy array, not a string)
    assert isinstance(test_user.iloc[0]["user_embedding"], np.ndarray)
    assert len(test_user.iloc[0]["user_embedding"]) == 384
    
    # Check other fields
    assert test_user.iloc[0]["gender"] == "male"
    assert test_user.iloc[0]["device"] == "phone"

def test_load_items(seed_data):
    df = load_items()
    
    # Check if the dataframe contains our test items
    target_item = df[df["item_id"] == "item_9991"]
    assert not target_item.empty
    
    # Verify columns
    assert "item_embedding" in df.columns
    assert "category" in df.columns
    
    # Verify values
    assert target_item.iloc[0]["category"] == "Tech"
    assert target_item.iloc[0]["title"] == "Integration Target"
    
    # Verify embedding parsing
    assert isinstance(target_item.iloc[0]["item_embedding"], np.ndarray)

def test_load_interactions(seed_data):
    df = load_interactions()
    
    # Check for our test interaction
    interaction = df[(df["user_id"] == "user_9999") & (df["item_id"] == "item_9991")]
    assert not interaction.empty
    
    # Verify columns
    assert "interaction_type" in df.columns
    assert "duration" in df.columns
    
    # Verify values
    assert interaction.iloc[0]["interaction_type"] == "click"
    # Duration might be Timedelta
    assert isinstance(interaction.iloc[0]["duration"], pd.Timedelta)
