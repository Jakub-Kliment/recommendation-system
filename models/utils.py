import tensorflow as tf

# ------------------------------------------
# Users
# ------------------------------------------
USER_FEATURES = {
    "user_id": tf.int32,
    "age": tf.int32,
    "gender": tf.string,
    "region": tf.string,
    "visits": tf.int32,
    "pref_cat": tf.string,
    "subscription": tf.string,
    "created_at": tf.timestamp,
    "last_visit": tf.timestamp,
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
    "item_id": tf.int32,
    "category": tf.string,
    "title": tf.string,
    "publish_date": tf.timestamp,
    "last_modification": tf.timestamp,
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
    "interaction_id": tf.int32,
    "user_id": tf.int32,
    "item_id": tf.int32,
    "interaction_type": tf.string,
    "action_time": tf.timestamp,
    "duration": tf.int32,
    
}

