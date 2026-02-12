import tensorflow as tf
import numpy as np
import pandas as pd
from .build_dataset import build_training_dataframe, RANKING_FEATURE_DESCRIPTION
from .load_items import load_items

def _parse_ranking_fn(example_proto):
    """Parses a single ranking example from TFRecord."""
    features = tf.io.parse_single_example(example_proto, RANKING_FEATURE_DESCRIPTION)
    
    labels = {
        "click_label": features.pop("click_label"),
        "read_label": features.pop("read_label"),
        "share_label": features.pop("share_label"),
    }
    
    # We don't need these IDs for training the model itself, 
    # but they might be in the features if we need them for debugging.
    # The models usually only care about embeddings and metadata.
    if "user_id" in features:
        features.pop("user_id")
    if "item_id" in features:
        features.pop("item_id")
    if "title" in features:
        features.pop("title")
        
    return features, labels

def build_ranking_dataset_from_tfrecords(tfrecord_path, batch_size=128, shuffle=True):
    """
    Production-grade ranking dataset loader using TFRecords.
    """
    dataset = tf.data.TFRecordDataset(tfrecord_path)
    
    if shuffle:
        dataset = dataset.shuffle(10000)
        
    dataset = dataset.map(_parse_ranking_fn, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset

def build_ranking_dataset(negatives_per_positive=10, batch_size=128):
    """
    Builds a dataset for ranking with negative sampling and multiple objectives.
    """
    df_pos = build_training_dataframe()
    
    # Define Multiple Labels for MTL
    df_pos["click_label"] = 1.0
    df_pos["read_label"] = df_pos["interaction_type"].apply(
        lambda x: 1.0 if x in ["read", "like", "comment", "donate"] else 0.0
    )
    df_pos["share_label"] = df_pos["interaction_type"].apply(
        lambda x: 1.0 if x == "share" else 0.0
    )
    
    all_items = load_items()
    all_item_ids = all_items["item_id"].unique()
    
    users = df_pos["user_id"].values
    num_negatives = len(df_pos) * negatives_per_positive
    sampled_item_ids = np.random.choice(all_item_ids, size=num_negatives)
    users_repeated = np.repeat(users, negatives_per_positive)
    
    # Negative DataFrame (All labels are 0.0)
    df_neg = pd.DataFrame({
        "user_id": users_repeated,
        "item_id": sampled_item_ids,
        "click_label": 0.0,
        "read_label": 0.0,
        "share_label": 0.0
    })
    
    # FILTER: Remove negative samples that are actually positive interactions (Vectorized)
    df_neg = df_neg.merge(
        df_pos[["user_id", "item_id"]], 
        on=["user_id", "item_id"], 
        how="left", 
        indicator=True
    )
    df_neg = df_neg[df_neg["_merge"] == "left_only"].drop(columns=["_merge"])
    
    user_features_cols = ["user_id", "age", "gender", "region", "visits", "pref_cat", "subscription", "device", "user_embedding", "history"]
    df_users_unique = df_pos[user_features_cols].drop_duplicates("user_id")
    
    item_features_cols = ["item_id", "category", "lang", "title", "publish_date", "item_embedding"]
    df_items_all = all_items[item_features_cols]
    
    df_neg = df_neg.merge(df_users_unique, on="user_id", how="left")
    df_neg = df_neg.merge(df_items_all, on="item_id", how="left")
    df_neg = df_neg.dropna()
    
    keep_cols = [
        "user_id", "age", "gender", "region", "visits", "pref_cat", "subscription", "device", "user_embedding", "history",
        "item_id", "category", "lang", "title", "publish_date", "item_embedding",
        "click_label", "read_label", "share_label"
    ]
    
    df_pos_clean = df_pos[[c for c in keep_cols if c in df_pos.columns]]
    df_neg_clean = df_neg[[c for c in keep_cols if c in df_neg.columns]]
    
    df_final = pd.concat([df_pos_clean, df_neg_clean], axis=0, ignore_index=True)
    df_final = df_final.sample(frac=1).reset_index(drop=True)

    str_cols = ["gender", "region", "pref_cat", "subscription", "device", "category", "lang", "title"]
    for c in str_cols:
        if c in df_final.columns:
            df_final[c] = df_final[c].fillna("").astype(str)
            
    int_cols = ["age", "visits"]
    for c in int_cols:
         if c in df_final.columns:
             df_final[c] = df_final[c].fillna(0).astype("int64")
             
    if "publish_date" in df_final.columns:
        if pd.api.types.is_datetime64_any_dtype(df_final["publish_date"]):
             df_final["publish_date"] = df_final["publish_date"].astype("int64") // 10**9
        else:
             df_final["publish_date"] = pd.to_numeric(df_final["publish_date"], errors='coerce').fillna(0).astype("int64")

    data_dict = dict(df_final)
    
    for col in ["user_embedding", "item_embedding", "history"]:
        if col in data_dict:
            sample = data_dict[col].iloc[0] if len(data_dict[col]) > 0 else None
            
            if col == "history":
                 # history is already list of strings, just stack
                 data_dict[col] = np.stack(data_dict[col].values)
            elif isinstance(sample, str):
                 data_dict[col] = np.stack(data_dict[col].apply(lambda x: np.fromstring(x[1:-1], sep=",") if isinstance(x, str) else np.zeros(384)).values)
            else:
                 data_dict[col] = np.stack(data_dict[col].apply(lambda x: x if isinstance(x, (np.ndarray, list)) else np.zeros(384)).values)
            
            if col != "history":
                data_dict[col] = data_dict[col].astype(np.float32)

    ds = tf.data.Dataset.from_tensor_slices(data_dict)
    
    def _serialize_ranking_row(row):
        features = {}
        for key in ["user_embedding", "age", "gender", "region", "visits", "pref_cat", "subscription", "device", "history"]:
            if key in row:
                features[key] = row[key]
        
        for key in ["item_embedding", "category", "lang", "publish_date"]:
             if key in row:
                features[key] = row[key]

        features["user_embedding"] = tf.cast(features["user_embedding"], tf.float32)
        features["item_embedding"] = tf.cast(features["item_embedding"], tf.float32)
        
        # Multiple Labels for MTL
        labels = {
            "click_label": tf.cast(row["click_label"], tf.float32),
            "read_label": tf.cast(row["read_label"], tf.float32),
            "share_label": tf.cast(row["share_label"], tf.float32),
        }
        
        return features, labels

    ds = ds.map(_serialize_ranking_row, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    return ds

