import pytest
from unittest.mock import MagicMock, patch
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_pipeline.llm_enrichment import enrich_items

@patch("data_pipeline.llm_enrichment.SentenceTransformer")
@patch("data_pipeline.llm_enrichment.pipeline")
@patch("data_pipeline.llm_enrichment.query")
@patch("data_pipeline.llm_enrichment.get_db_cursor")
def test_enrich_items_full_flow(mock_cursor_cm, mock_query, mock_pipeline, mock_transformer):
    """Verify that enrich_items fetches data, calls models, and updates DB."""
    
    # 1. Setup Mock Data (2 items for batching)
    mock_query.return_value = pd.DataFrame([
        {"item_id": "item1", "title": "Tesla Stock News", "category": "News"},
        {"item_id": "item2", "title": "Mars Mission", "category": "News"}
    ])
    
    # 2. Mock SentenceTransformer
    mock_embed_instance = MagicMock()
    # Returns list of 2 embeddings
    mock_embed_instance.encode.return_value = [np.zeros(384), np.zeros(384)]
    mock_transformer.return_value = mock_embed_instance
    
    # 3. Mock Zero-Shot Classifier
    mock_classifier = MagicMock()
    # Returns list of 2 classifications
    mock_classifier.return_value = [
        {"labels": ["Business"]},
        {"labels": ["Science"]}
    ]
    mock_pipeline.return_value = mock_classifier
    
    # 4. Mock DB Cursor
    mock_cursor = mock_cursor_cm.return_value.__enter__.return_value
    
    # 5. Execute
    enrich_items(batch_size=2)
    
    # 6. Assertions
    # Check if models were called with lists
    mock_embed_instance.encode.assert_called_once()
    assert len(mock_embed_instance.encode.call_args[0][0]) == 2
    
    # Check if DB update was called twice
    assert mock_cursor.execute.call_count == 2

@patch("data_pipeline.llm_enrichment.query")
def test_enrich_items_empty(mock_query):
    """Verify that enrich_items handles empty DB gracefully."""
    mock_query.return_value = pd.DataFrame()
    
    with patch("data_pipeline.llm_enrichment.SentenceTransformer") as mock_st:
        enrich_items()
        # Should return early before initializing heavy models
        mock_st.assert_not_called()
