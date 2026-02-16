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

def enrich_items():
    logger.info("Initializing LLM models...")
    # Embedding model
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Topic Classification model (Zero-Shot)
    classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    
    logger.info("Fetching items for enrichment...")
    sql = "SELECT item_id, title, category FROM Items"
    items_df = query(sql)
    
    if items_df.empty:
        logger.info("No items found.")
        return

    logger.info(f"Generating features for {len(items_df)} items...")
    
    with get_db_cursor(commit=True) as cursor:
        for i, row in items_df.iterrows():
            item_id = row["item_id"]
            text = f"{row['title']} {row['category']}"
            
            # 1. Semantic Embedding
            embedding = embed_model.encode([text])[0].tolist()
            
            # 2. Semantic Topic (Zero-Shot)
            # We take the top topic from our pre-defined list
            classification = classifier(text, candidate_labels=TOPICS)
            top_topic = classification["labels"][0]
            
            # Update item_embedding and we can also update category if it was generic
            cursor.execute(
                "UPDATE Items SET item_embedding = %s, category = %s WHERE item_id = %s",
                (str(embedding), top_topic, item_id)
            )
            
            if i % 10 == 0:
                logger.info(f"Processed {i}/{len(items_df)} items...")
            
    logger.info("LLM Enrichment complete.")

if __name__ == "__main__":
    enrich_items()
