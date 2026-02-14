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

    print("Loading data for serialization...")
    users = load_users()
    items = load_items()
    interactions = load_interactions()

    # Data Cleaning and Preparation
    interactions = interactions.sort_values(["user_id", "action_time"])

    def _generate_history_series(item_ids_series, n=10):
        item_ids = item_ids_series.tolist()
        history_list = []
        for i in range(len(item_ids)):
            h = item_ids[max(0, i-n):i]
            h = ([""] * (n - len(h))) + h
            history_list.append(h)
        return history_list

    print("Generating user history sequences...")
    interactions["history"] = interactions.groupby("user_id")["item_id"].transform(lambda x: _generate_history_series(x))

    # Convert timestamps
    datetime_cols = ["created_at", "last_visit", "publish_date", "last_modification", "action_time"]
    for df_tmp in [users, items, interactions]:
        for col in datetime_cols:
            if col in df_tmp.columns:
                if pd.api.types.is_datetime64_any_dtype(df_tmp[col]):
                    df_tmp[col] = df_tmp[col].astype("int64") // 10**9
                else:
                    df_tmp[col] = pd.to_numeric(df_tmp[col], errors='coerce').fillna(0).astype("int64")

    # Merge
    df = interactions.merge(users, on="user_id", how="inner")
    df = df.merge(items, on="item_id", how="inner")

    df = df.dropna(subset=["user_embedding", "item_embedding"])
    
    # Fill NaNs
    str_cols = ["gender", "region", "pref_cat", "subscription", "device", "category", "lang", "title"]
    for c in str_cols:
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str)
            
    int_cols = ["age", "visits"]
    for c in int_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype("int64")

    # --- METADATA EXTRACTION ---
    print("Extracting metadata...")
    metadata = {
        "vocabularies": {},
        "stats": {}
    }
    
    # Vocabularies
    cat_features = ["gender", "region", "pref_cat", "subscription", "device", "category", "lang", "item_id"]
    for feature in cat_features:
        if feature in df.columns:
            metadata["vocabularies"][feature] = df[feature].unique().tolist()
        elif feature in items.columns:
             metadata["vocabularies"][feature] = items[feature].unique().tolist()

    # Stats for Normalization
    for col in ["age", "visits", "publish_date"]:
        if col in df.columns:
            metadata["stats"][col] = {
                "mean": float(df[col].mean()),
                "variance": float(df[col].var())
            }

    output_dir = os.path.join(os.path.dirname(__file__), '../data/processed')
    os.makedirs(output_dir, exist_ok=True)
    
    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f)
    print(f"Metadata saved to {metadata_path}")

    # --- 1. Retrieval TFRecords (Positives Only) ---
    print("Writing Retrieval TFRecords...")
    retrieval_path = os.path.join(output_dir, "retrieval.tfrecord")
    with tf.io.TFRecordWriter(retrieval_path) as writer:
        for _, row in df.iterrows():
            example = create_retrieval_example(row)
            writer.write(example.SerializeToString())
    print(f"Retrieval TFRecords saved to {retrieval_path}")

    # --- 2. Ranking TFRecords (Positives + Negatives) ---
    print("Preparing Ranking data with negative sampling...")
    df_pos = df.copy()
    df_pos["click_label"] = 1.0
    df_pos["read_label"] = df_pos["interaction_type"].apply(
        lambda x: 1.0 if x in ["read", "like", "comment", "donate"] else 0.0
    )
    df_pos["share_label"] = df_pos["interaction_type"].apply(
        lambda x: 1.0 if x == "share" else 0.0
    )

    all_item_ids = items["item_id"].unique()
    negatives_per_positive = 5
    
    users_list = df_pos["user_id"].values
    num_negatives = len(df_pos) * negatives_per_positive
    sampled_item_ids = np.random.choice(all_item_ids, size=num_negatives)
    users_repeated = np.repeat(users_list, negatives_per_positive)
    
    df_neg = pd.DataFrame({
        "user_id": users_repeated,
        "item_id": sampled_item_ids,
        "click_label": 0.0,
        "read_label": 0.0,
        "share_label": 0.0
    })
    
    # Filter negatives
    df_neg = df_neg.merge(
        df_pos[["user_id", "item_id"]], 
        on=["user_id", "item_id"], 
        how="left", 
        indicator=True
    )
    df_neg = df_neg[df_neg["_merge"] == "left_only"].drop(columns=["_merge"])
    
    # Add features to negatives
    user_features_cols = ["user_id", "age", "gender", "region", "visits", "pref_cat", "subscription", "device", "user_embedding", "history"]
    df_users_unique = df[user_features_cols].drop_duplicates("user_id")
    
    item_features_cols = ["item_id", "category", "lang", "title", "publish_date", "item_embedding"]
    df_items_all = items[item_features_cols]
    
    df_neg = df_neg.merge(df_users_unique, on="user_id", how="left")
    df_neg = df_neg.merge(df_items_all, on="item_id", how="left")
    df_neg = df_neg.dropna()

    # Combine and Shuffle
    df_ranking = pd.concat([df_pos, df_neg], axis=0, ignore_index=True)
    df_ranking = df_ranking.sample(frac=1).reset_index(drop=True)

    print("Writing Ranking TFRecords...")
    ranking_path = os.path.join(output_dir, "ranking.tfrecord")
    with tf.io.TFRecordWriter(ranking_path) as writer:
        for _, row in df_ranking.iterrows():
            example = create_ranking_example(row)
            writer.write(example.SerializeToString())
    print(f"Ranking TFRecords saved to {ranking_path}")

if __name__ == "__main__":
    serialize_data()

if __name__ == "__main__":
    serialize_data()
