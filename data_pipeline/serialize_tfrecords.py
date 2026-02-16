import os
import sys
import tensorflow as tf
import numpy as np
import pandas as pd
import json
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_pipeline.load_users import load_users
from data_pipeline.load_items import load_items
from data_pipeline.load_interactions import load_interactions
from data_pipeline.data_quality import run_quality_check
from data_pipeline.db_connection import query, query_stream, get_db_cursor
from models.utils import USER_FEATURES, ITEM_FEATURES, INTERACTION_FEATURES

def _bytes_feature(value):
    """Returns a bytes_list from a string / byte."""
    if isinstance(value, type(tf.constant(0))):
        value = value.numpy()
    if isinstance(value, list):
        value = [v.encode('utf-8') if isinstance(v, str) else v for v in value]
    elif isinstance(value, str):
        value = value.encode('utf-8')
    
    if isinstance(value, list):
        return tf.train.Feature(bytes_list=tf.train.BytesList(value=value))
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))

def _float_feature(value):
    """Returns a float_list from a float / double."""
    if isinstance(value, (np.ndarray, list)):
        return tf.train.Feature(float_list=tf.train.FloatList(value=np.array(value).flatten()))
    return tf.train.Feature(float_list=tf.train.FloatList(value=[value]))

def _int64_feature(value):
    """Returns an int64_list from a bool / enum / int / uint."""
    if isinstance(value, (np.ndarray, list)):
        return tf.train.Feature(int64_list=tf.train.Int64List(value=np.array(value).flatten()))
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))

def create_retrieval_example(row):
    feature = {}
    
    # User Features
    feature['user_id'] = _bytes_feature(row['user_id'])
    feature['age'] = _int64_feature(int(row['age']))
    feature['gender'] = _bytes_feature(str(row['gender']))
    feature['region'] = _bytes_feature(str(row['region']))
    feature['visits'] = _int64_feature(int(row['visits']))
    feature['pref_cat'] = _bytes_feature(str(row['pref_cat']))
    feature['subscription'] = _bytes_feature(str(row['subscription']))
    feature['device'] = _bytes_feature(str(row['device']))
    feature['user_embedding'] = _float_feature(row['user_embedding'])
    feature['history'] = _bytes_feature(list(row['history']))

    # Item Features
    feature['item_id'] = _bytes_feature(row['item_id'])
    feature['action_time'] = _int64_feature(int(row['action_time']))
    feature['category'] = _bytes_feature(str(row['category']))
    feature['title'] = _bytes_feature(str(row['title']))
    feature['lang'] = _bytes_feature(str(row['lang']))
    feature['publish_date'] = _int64_feature(int(row['publish_date']))
    feature['item_embedding'] = _float_feature(row['item_embedding'])
    
    return tf.train.Example(features=tf.train.Features(feature=feature))

def create_ranking_example(row):
    example = create_retrieval_example(row)
    
    # Add Ranking Labels
    example.features.feature['click_label'].CopyFrom(_float_feature(float(row['click_label'])))
    example.features.feature['read_label'].CopyFrom(_float_feature(float(row['read_label'])))
    example.features.feature['share_label'].CopyFrom(_float_feature(float(row['share_label'])))
    
    return example

def serialize_data():
    print("Running data quality checks...")
    if not run_quality_check():
        print("Data quality checks failed. Aborting serialization.")
        sys.exit(1)

    output_dir = os.path.join(os.path.dirname(__file__), '../data/processed')
    os.makedirs(output_dir, exist_ok=True)

    # --- 1. SQL-BASED METADATA EXTRACTION ---
    print("Extracting metadata via SQL...")
    metadata = {"vocabularies": {}, "stats": {}}
    
    with get_db_cursor() as cursor:
        # Vocabularies
        cat_features = ["gender", "region", "pref_cat", "subscription", "device"]
        for feat in cat_features:
            cursor.execute(f"SELECT DISTINCT {feat}::text FROM Users WHERE {feat} IS NOT NULL")
            metadata["vocabularies"][feat] = [r[0] for r in cursor.fetchall()]
        
        cursor.execute("SELECT DISTINCT category FROM Items")
        metadata["vocabularies"]["category"] = [r[0] for r in cursor.fetchall()]
        
        cursor.execute("SELECT DISTINCT lang FROM Items")
        metadata["vocabularies"]["lang"] = [r[0] for r in cursor.fetchall()]
        
        cursor.execute("SELECT DISTINCT item_id FROM Items")
        metadata["vocabularies"]["item_id"] = [r[0] for r in cursor.fetchall()]
        all_item_ids = np.array(metadata["vocabularies"]["item_id"])

        # Stats
        for col in ["age", "visits"]:
            cursor.execute(f"SELECT AVG({col}), VARIANCE({col}) FROM Users")
            avg, var = cursor.fetchone()
            metadata["stats"][col] = {"mean": float(avg or 0), "variance": float(var or 0)}
            
        # Logarithmic Freshness Stats (based on Interactions to capture distribution at event time)
        # log1p( (action_time - publish_date) / 3600 )
        sql_freshness = """
            SELECT 
                AVG(LN(1 + GREATEST(0, EXTRACT(EPOCH FROM (i.action_time - it.publish_date)) / 3600))),
                VARIANCE(LN(1 + GREATEST(0, EXTRACT(EPOCH FROM (i.action_time - it.publish_date)) / 3600)))
            FROM Interactions i
            JOIN Items it ON i.item_id = it.item_id
        """
        cursor.execute(sql_freshness)
        avg, var = cursor.fetchone()
        metadata["stats"]["freshness"] = {"mean": float(avg or 0), "variance": float(var or 0)}

    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f)
    print(f"Metadata saved to {metadata_path}")

    # Load items for negative sampling features (fits in memory for now)
    print("Loading items for negative sampling...")
    items_df = load_items()
    items_map = items_df.set_index("item_id").to_dict('index')
    # Convert item_embeddings in map
    for item_id in items_map:
        it = items_map[item_id]
        if isinstance(it["publish_date"], pd.Timestamp):
            it["publish_date"] = it["publish_date"].timestamp()
        else:
            it["publish_date"] = pd.to_numeric(it["publish_date"], errors='coerce') or 0

    # Group item IDs by category for Hard Negative Mining
    print("Grouping items by category for hard negative mining...")
    items_by_cat = {}
    for item_id, it in items_map.items():
        cat = it["category"]
        if cat not in items_by_cat:
            items_by_cat[cat] = []
        items_by_cat[cat].append(item_id)
    # Convert to numpy arrays for faster sampling
    for cat in items_by_cat:
        items_by_cat[cat] = np.array(items_by_cat[cat])

    # --- 2. STREAMED PROCESSING ---
    print("Starting streamed serialization...")
    
    sql_merged = """
        SELECT 
            i.user_id, i.item_id, i.interaction_type,
            EXTRACT(EPOCH FROM i.action_time)::int as action_time,
            u.age, u.gender::text, u.region, u.visits, u.pref_cat, u.subscription::text, u.device::text,
            u.user_embedding::text,
            it.category, it.lang, it.title,
            EXTRACT(EPOCH FROM it.publish_date)::int as publish_date,
            it.item_embedding::text
        FROM Interactions i
        JOIN Users u ON i.user_id = u.user_id
        JOIN Items it ON i.item_id = it.item_id
        ORDER BY i.user_id, i.action_time
    """

    retrieval_path = os.path.join(output_dir, "retrieval.tfrecord")
    ranking_path = os.path.join(output_dir, "ranking.tfrecord")
    
    history_tracker = {} # user_id -> list of last 10 item_ids
    negatives_per_positive = 5
    hard_negative_ratio = 0.4 # 40% same-category, 60% random

    with tf.io.TFRecordWriter(retrieval_path) as ret_writer, \
         tf.io.TFRecordWriter(ranking_path) as rank_writer:
        
        for chunk in query_stream(sql_merged, chunk_size=5000):
            # Process Embeddings
            chunk["user_embedding"] = chunk["user_embedding"].apply(
                lambda x: np.fromstring(x[1:-1], sep=",") if x else np.zeros(128)
            )
            chunk["item_embedding"] = chunk["item_embedding"].apply(
                lambda x: np.fromstring(x[1:-1], sep=",") if x else np.zeros(384)
            )
            
            for _, row in chunk.iterrows():
                uid = row["user_id"]
                if uid not in history_tracker:
                    history_tracker[uid] = []
                
                # Current history (before this interaction)
                hist = history_tracker[uid][-10:]
                row["history"] = ([""] * (10 - len(hist))) + hist
                
                # Update tracker
                history_tracker[uid].append(row["item_id"])
                if len(history_tracker[uid]) > 20: 
                    history_tracker[uid] = history_tracker[uid][-10:]

                # Write Retrieval
                ret_writer.write(create_retrieval_example(row).SerializeToString())
                
                # Write Ranking (Positive)
                row_rank = row.copy()
                row_rank["click_label"] = 1.0
                row_rank["read_label"] = 1.0 if row["interaction_type"] in ["read", "like", "comment", "donate"] else 0.0
                row_rank["share_label"] = 1.0 if row["interaction_type"] == "share" else 0.0
                rank_writer.write(create_ranking_example(row_rank).SerializeToString())
                
                # Negative Sampling
                num_hard = int(negatives_per_positive * hard_negative_ratio)
                num_rand = negatives_per_positive - num_hard
                
                neg_pool = []
                
                # 1. Hard Negatives (Same Category)
                cat = row["category"]
                if cat in items_by_cat and len(items_by_cat[cat]) > 1:
                    hard_negs = np.random.choice(items_by_cat[cat], size=num_hard)
                    neg_pool.extend(hard_negs)
                else:
                    # Fallback to random if category is tiny
                    num_rand += num_hard
                
                # 2. Random Negatives
                rand_negs = np.random.choice(all_item_ids, size=num_rand)
                neg_pool.extend(rand_negs)

                for neg_item_id in neg_pool:
                    if neg_item_id != row["item_id"] and neg_item_id in items_map:
                        neg_row = row.copy()
                        neg_row.update(items_map[neg_item_id])
                        neg_row["item_id"] = neg_item_id
                        neg_row["click_label"] = 0.0
                        neg_row["read_label"] = 0.0
                        neg_row["share_label"] = 0.0
                        rank_writer.write(create_ranking_example(neg_row).SerializeToString())

                        
    print(f"Streamed serialization complete. Files saved to {output_dir}")

if __name__ == "__main__":
    serialize_data()
