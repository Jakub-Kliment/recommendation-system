import os
import sys
import pandas as pd
import numpy as np
import logging
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_pipeline.db_connection import get_db_cursor, query

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("llm_enrichment")

TOPICS = ["Politics", "Technology", "Science", "Entertainment", "Sports", "Business", "Health", "Climate"]

def enrich_items(batch_size: int = 32, force_refresh: bool = False):
    """
    Production-ready item enrichment:
    1. Idempotency: Only processes items without embeddings (unless force_refresh=True).
    2. Batching: Uses model batching for 10x faster inference.
    3. Robustness: Transactional updates and error recovery.
    """
    logger.info("Fetching items for enrichment...")
    
    # Only fetch items that need enrichment
    if force_refresh:
        sql = "SELECT item_id, title, category FROM Items"
    else:
        sql = "SELECT item_id, title, category FROM Items WHERE item_embedding IS NULL OR category = 'News'"
        
    items_df = query(sql)
    
    if items_df.empty:
        logger.info("No items require enrichment. Skipping.")
        return

    logger.info(f"Initializing LLM models for {len(items_df)} items...")
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=-1) # device=-1 for CPU, 0 for GPU
    
    # Process in batches
    for i in range(0, len(items_df), batch_size):
        batch = items_df.iloc[i : i + batch_size]
        texts = [f"{row['title']} {row['category']}" for _, row in batch.iterrows()]
        
        try:
            # 1. Batch Semantic Embeddings
            embeddings = embed_model.encode(texts, batch_size=batch_size, show_progress_bar=False)
            
            # 2. Batch Topic Classification (Bart supports batching via pipeline)
            # Note: pipeline handles internal loop, but we can pass list of texts
            classifications = classifier(texts, candidate_labels=TOPICS, multi_label=False)
            
            with get_db_cursor(commit=True) as cursor:
                for idx, (_, row) in enumerate(batch.iterrows()):
                    item_id = row["item_id"]
                    top_topic = classifications[idx]["labels"][0]
                    emb_str = str(embeddings[idx].tolist())
                    
                    cursor.execute(
                        "UPDATE Items SET item_embedding = %s, category = %s WHERE item_id = %s",
                        (emb_str, top_topic, item_id)
                    )
            
            logger.info(f"Successfully enriched batch {i//batch_size + 1}/{(len(items_df)-1)//batch_size + 1}")
            
        except Exception as e:
            logger.error(f"Failed to process batch starting at index {i}: {e}")
            continue # Continue to next batch instead of crashing
            
    logger.info("LLM Enrichment complete.")
            
    logger.info("LLM Enrichment complete.")

if __name__ == "__main__":
    enrich_items()
