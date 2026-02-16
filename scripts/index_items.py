import os
import sys
import tensorflow as tf
import numpy as np
import psycopg2
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_pipeline.db_connection import get_db_cursor
from data_pipeline.load_items import load_items

load_dotenv()

def index_items():
    print("Loading Item Tower...")
    base_path = os.path.join(os.path.dirname(__file__), '../saved_models')
    
    try:
        if os.path.exists(base_path):
            subdirs = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d)) and "ranker" not in d]
            subdirs.sort(reverse=True)
            if not subdirs:
                raise FileNotFoundError("No model versions found.")
            latest_version = subdirs[0]
            model_path = os.path.join(base_path, latest_version, 'item_tower')
        else:
             raise FileNotFoundError(f"Base path {base_path} does not exist.")
             
        print(f"Loading model from: {model_path}")
        item_model = tf.saved_model.load(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Did you run scripts/train.py?")
        return

    print("Fetching items from DB...")
    items_df = load_items()
    
    if items_df.empty:
        print("No items found to index.")
        return

    print(f"Processing {len(items_df)} items...")
    
    batch_size = 384
    
    item_ids = items_df["item_id"].values
    embeddings_raw = np.stack(items_df["item_embedding"].values)
    categories = items_df["category"].values
    langs = items_df["lang"].values
    titles = items_df["title"].values
    
    # Convert publish_date to timestamp
    publish_dates = (items_df["publish_date"].astype("int64") // 10**9).values

    for i in range(0, len(items_df), batch_size):
        end = min(i + batch_size, len(items_df))
        batch_ids = item_ids[i:end]
        batch_emb_raw = embeddings_raw[i:end]
        batch_cats = categories[i:end]
        batch_langs = langs[i:end]
        batch_titles = titles[i:end]
        batch_pub = publish_dates[i:end]

        input_id = tf.convert_to_tensor(batch_ids, dtype=tf.string)
        input_emb = tf.convert_to_tensor(batch_emb_raw, dtype=tf.float32)
        input_cat = tf.convert_to_tensor(batch_cats, dtype=tf.string)
        input_lang = tf.convert_to_tensor(batch_langs, dtype=tf.string)
        input_title = tf.convert_to_tensor(batch_titles, dtype=tf.string)
        input_pub = tf.convert_to_tensor(batch_pub, dtype=tf.int64)
        input_now = tf.cast(tf.repeat(tf.timestamp(), len(batch_ids)), tf.int64)
        
        inputs = {
            "item_id": input_id,
            "item_embedding": input_emb,
            "category": input_cat,
            "lang": input_lang,
            "title": input_title,
            "publish_date": input_pub,
            "action_time": input_now
        }
        
        try:
            projected_embeddings = item_model(inputs)
        except Exception:
            concrete_func = item_model.signatures["serving_default"]
            result = concrete_func(**inputs)
            projected_embeddings = result[list(result.keys())[0]]

        projected_np = projected_embeddings.numpy()
        
        # Use pooled connection for updates
        with get_db_cursor(commit=True) as cursor:
            for j, item_id in enumerate(batch_ids):
                emb_vector = projected_np[j].tolist()
                cursor.execute(
                    "UPDATE Items SET item_retrieval_embedding = %s WHERE item_id = %s",
                    (str(emb_vector), item_id)
                )
            
        print(f"Indexed items {i} to {end}")

    print("Indexing complete.")

if __name__ == "__main__":
    index_items()
