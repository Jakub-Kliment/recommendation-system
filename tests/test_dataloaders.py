import pytest
import sys
import os
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_pipeline.load_users import load_users
from data_pipeline.load_items import load_items
from data_pipeline.load_interactions import load_interactions

def test_load_users(seed_data):
    df = load_users()
    
    test_user = df[df["user_id"] == "user_9999"]
    assert not test_user.empty
    assert "user_embedding" in df.columns
    assert isinstance(test_user.iloc[0]["user_embedding"], np.ndarray)
    assert len(test_user.iloc[0]["user_embedding"]) == 384
    
    assert test_user.iloc[0]["gender"] == "male"
    assert test_user.iloc[0]["device"] == "phone"

def test_load_items(seed_data):
    df = load_items()
    
    target_item = df[df["item_id"] == "item_9991"]
    assert not target_item.empty
    
    assert "item_embedding" in df.columns
    assert "category" in df.columns
    
    assert target_item.iloc[0]["category"] == "Tech"
    assert target_item.iloc[0]["title"] == "Integration Target"
    
    assert isinstance(target_item.iloc[0]["item_embedding"], np.ndarray)

def test_load_interactions(seed_data):
    df = load_interactions()
    
    interaction = df[(df["user_id"] == "user_9999") & (df["item_id"] == "item_9991")]
    assert not interaction.empty
    
    assert "interaction_type" in df.columns
    assert "duration" in df.columns
    
    assert interaction.iloc[0]["interaction_type"] == "click"
    assert isinstance(interaction.iloc[0]["duration"], pd.Timedelta)
