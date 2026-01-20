import tensorflow as tf

# ------------------------------------------
# Users
# ------------------------------------------
USER_FEATURES = {
    "user_id": tf.string,
    "age": tf.int64,
    "gender": tf.string,
    "region": tf.string,
    "visits": tf.int64,
    "pref_cat": tf.string,
    "subscription": tf.string,
    "created_at": tf.int64,
    "last_visit": tf.int64,
    "device": tf.string,
    "user_embedding": tf.float32,  # vector(384)
}

# shapes for users
USER_SHAPES = {
    "user_embedding": (384,),
}

# ------------------------------------------
# Items
# ------------------------------------------
ITEM_FEATURES = {
    "item_id": tf.string,
    "category": tf.string,
    "title": tf.string,
    "publish_date": tf.int64,
    "last_modification": tf.int64,
    "lang": tf.string,
    "item_embedding": tf.float32,
}

ITEM_SHAPES = {
    "item_embedding": (384,),
}

# ------------------------------------------
# Interactions
# ------------------------------------------
INTERACTION_FEATURES = {
    "interaction_id": tf.int64,
    "user_id": tf.string,
    "item_id": tf.string,
    "interaction_type": tf.string,
    "action_time": tf.int64,
    "duration": tf.int64,
}

