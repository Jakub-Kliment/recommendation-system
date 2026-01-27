import tensorflow as tf
import numpy as np
import pandas as pd

from .load_users import load_users
from .load_items import load_items
from .load_interactions import load_interactions
from models.utils import USER_FEATURES, ITEM_FEATURES, INTERACTION_FEATURES


def build_training_dataframe():
    """Merge Users and Items onto Interactions and build sequences."""
    users = load_users()
    items = load_items()
    interactions = load_interactions()

    # Sort by time to build sequences
    interactions = interactions.sort_values(["user_id", "action_time"])

    # Generate history (last 10 item_ids)
    def _generate_history_series(item_ids_series, n=10):
        item_ids = item_ids_series.tolist()
        history_list = []
        for i in range(len(item_ids)):
            h = item_ids[max(0, i-n):i]
            h = ([""] * (n - len(h))) + h
            history_list.append(h)
        return history_list

    interactions["history"] = interactions.groupby("user_id")["item_id"].transform(lambda x: _generate_history_series(x))

    df = interactions.merge(users, on="user_id", how="inner")
    df = df.merge(items, on="item_id", how="inner")

    df = df.dropna(subset=["user_embedding", "item_embedding"])
    
    datetime_cols = ["created_at", "last_visit", "publish_date", "last_modification", "action_time"]
    for col in datetime_cols:
        if col in df.columns:
            df[col] = df[col].astype("int64") // 10**9

    if "duration" in df.columns:
        # Ensure duration is timedelta
        df["duration"] = pd.to_timedelta(df["duration"])
        df["duration"] = df["duration"].dt.total_seconds().fillna(0).astype("int32")

    valid_cols = set(USER_FEATURES.keys()) | set(ITEM_FEATURES.keys()) | set(INTERACTION_FEATURES.keys())

    valid_cols.add("user_embedding")
    valid_cols.add("item_embedding")
    
    df = df[[c for c in df.columns if c in valid_cols]]

    # Fill NaNs for categorical features to prevent StringLookup failure
    str_cols = ["gender", "region", "pref_cat", "subscription", "device", "category", "lang", "title"]
    for c in str_cols:
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str)
            
    # Fill NaNs for numerical features
    int_cols = ["age", "visits"]
    for c in int_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype("int64")

    return df


def _serialize_row(row):
    """Converts a dictionary of tensors to a (features, label) tuple."""
    features = {}
    for key in USER_FEATURES:
        if key in row:
            features[key] = row[key]
    for key in ITEM_FEATURES:
        if key in row:
            features[key] = row[key]

    features["user_embedding"] = tf.cast(features["user_embedding"], tf.float32)
    features["item_embedding"] = tf.cast(features["item_embedding"], tf.float32)

    label = features["item_id"]
    return features, label


def build_tf_dataset(batch_size=128, shuffle=True, shuffle_buffer_size=10_000):
    """Builds a TF Dataset from the training dataframe."""
    df = build_training_dataframe()
    
    data_dict = dict(df)
    
    for col in ["user_embedding", "item_embedding", "history"]:
        if col in data_dict:
            data_dict[col] = np.stack(data_dict[col].values)

    ds = tf.data.Dataset.from_tensor_slices(data_dict)
    ds = ds.map(_serialize_row, num_parallel_calls=tf.data.AUTOTUNE)

    if shuffle:
        ds = ds.shuffle(shuffle_buffer_size)

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return ds
