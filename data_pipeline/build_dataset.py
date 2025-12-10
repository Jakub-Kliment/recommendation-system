import tensorflow as tf

from .load_users import load_users
from .load_items import load_items
from .load_interactions import load_interactions
from models.utils import USER_FEATURES, ITEM_FEATURES


def build_training_dataframe():
    """Merge Users and Items onto Interactions."""
    users = load_users()
    items = load_items()
    interactions = load_interactions()

    df = interactions.merge(users, on="user_id", how="inner")
    df = df.merge(items, on="item_id", how="inner")

    df = df.dropna(subset=["user_embedding", "item_embedding"])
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

    ds = tf.data.Dataset.from_tensor_slices(dict(df))
    ds = ds.map(_serialize_row, num_parallel_calls=tf.data.AUTOTUNE)

    if shuffle:
        ds = ds.shuffle(shuffle_buffer_size)

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return ds
