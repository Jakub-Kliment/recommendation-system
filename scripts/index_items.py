import os
import sys
import tensorflow as tf
import numpy as np
import psycopg2
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_pipeline.db_connection import get_connection
from data_pipeline.load_items import load_items

load_dotenv()

def index_items():
    print("Loading Item Tower...")
    model_path = os.path.join(os.path.dirname(__file__), '../saved_models/item_tower')
    try:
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
    
    conn = get_connection()
    cursor = conn.cursor()
    
    batch_size = 384
    
    item_ids = items_df["item_id"].values
    embeddings_raw = np.stack(items_df["item_embedding"].values)
    
    for i in range(0, len(items_df), batch_size):
        end = min(i + batch_size, len(items_df))
        batch_ids = item_ids[i:end]
        batch_emb_raw = embeddings_raw[i:end]

        input_tensor = tf.convert_to_tensor(batch_emb_raw, dtype=tf.float32)
        
        try:
            inputs = {"item_embedding": input_tensor}
            projected_embeddings = item_model(inputs)
        except Exception:
            concrete_func = item_model.signatures["serving_default"]

            result = concrete_func(item_embedding=input_tensor)

            projected_embeddings = result[list(result.keys())[0]]

        projected_np = projected_embeddings.numpy()
        
        for j, item_id in enumerate(batch_ids):
            emb_vector = projected_np[j].tolist()
            cursor.execute(
                "UPDATE Items SET item_retrieval_embedding = %s WHERE item_id = %s",
                (str(emb_vector), int(item_id))
            )
            
        conn.commit()
        print(f"Indexed items {i} to {end}")

    cursor.close()
    conn.close()
    print("Indexing complete.")

if __name__ == "__main__":
    index_items()
