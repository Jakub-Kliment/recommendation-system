import os
import sys
import tensorflow as tf
import tensorflow_recommenders as tfrs
import numpy as np
from dotenv import load_dotenv

load_dotenv()

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.user_model import UserModel
from models.item_model import ItemModel
from models.retrieval_model import RetrievalModel
from data_pipeline.build_dataset import build_tf_dataset, build_training_dataframe
from data_pipeline.load_items import load_items

import os
import sys
import tensorflow as tf
import tensorflow_recommenders as tfrs
import numpy as np
import json
from dotenv import load_dotenv

load_dotenv()

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.user_model import UserModel
from models.item_model import ItemModel
from models.retrieval_model import RetrievalModel
from data_pipeline.build_dataset import build_retrieval_dataset_from_tfrecords
from data_pipeline.load_items import load_items

def train():
    data_dir = os.path.join(os.path.dirname(__file__), '../data/processed')
    metadata_path = os.path.join(data_dir, "metadata.json")
    tfrecord_path = os.path.join(data_dir, "retrieval.tfrecord")
    
    print(f"Loading metadata from {metadata_path}...")
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    
    vocabularies = metadata["vocabularies"]
    stats = metadata["stats"]

    print("Initializing User Model...")
    user_model = UserModel(vocabularies=vocabularies)
    user_model.set_stats(stats)
    
    print("Initializing Item Model...")
    item_model = ItemModel(vocabularies=vocabularies)
    item_model.set_stats(stats)

    print(f"Loading training dataset from {tfrecord_path}...")
    train_ds = build_retrieval_dataset_from_tfrecords(tfrecord_path, batch_size=128)

    print("Preparing candidates...")
    items_df = load_items()
    
    # Convert publish_date to timestamp (seconds) for candidates
    if "publish_date" in items_df.columns:
         items_df["publish_date"] = items_df["publish_date"].astype("int64") // 10**9
    
    items_dict = dict(items_df)

    valid_item_cols = {"item_id", "category", "lang", "item_embedding", "title", "publish_date"}
    items_dict = {k: v for k, v in items_dict.items() if k in valid_item_cols}

    if "item_embedding" in items_dict:
        items_dict["item_embedding"] = np.stack(items_dict["item_embedding"].values)
    
    # Fill NaNs for candidates to match training data
    for col in ["category", "lang", "title"]:
        if col in items_dict:
            items_dict[col] = items_dict[col].fillna("").astype(str).values
            
    items_ds = tf.data.Dataset.from_tensor_slices(items_dict)
    
    task = tfrs.tasks.Retrieval(
        metrics=tfrs.metrics.FactorizedTopK(
            candidates=items_ds.batch(128).map(item_model)
        )
    )

    # --- DISTRIBUTED TRAINING ---
    strategy = tf.distribute.get_strategy()
    if len(tf.config.list_physical_devices('GPU')) > 1:
        print(f"Detected {len(tf.config.list_physical_devices('GPU'))} GPUs. Using MirroredStrategy.")
        strategy = tf.distribute.MirroredStrategy()
    elif len(tf.config.list_physical_devices('GPU')) == 1:
        print("Detected 1 GPU. Using default strategy.")
    else:
        print("No GPU detected. Using CPU strategy.")

    with strategy.scope():
        model = RetrievalModel(user_model, item_model, task)
        model.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate=0.01))

    epochs = int(os.getenv("RETRIEVAL_EPOCHS", 3))
    print(f"Starting training for {epochs} epochs...")
    model.fit(train_ds, epochs=epochs)
    
    # Save to a fixed path for TFS (Version 1)
    # In production, we'd increment version numbers
    base_save_path = os.path.join(os.path.dirname(__file__), '../saved_models/retrieval/1')
    if os.path.exists(base_save_path):
        import shutil
        shutil.rmtree(base_save_path)
    os.makedirs(base_save_path, exist_ok=True)
    
    print(f"Saving User Tower to {base_save_path}...")
    tf.saved_model.save(user_model, base_save_path)
    
    # We also save item tower if needed for index updates, 
    # but TFS only needs the user tower for the 'user_tower' model name
    # We can save it as a separate model or version if we want to serve it too.
    item_save_path = os.path.join(os.path.dirname(__file__), '../saved_models/item_tower/1')
    if os.path.exists(item_save_path):
        import shutil
        shutil.rmtree(item_save_path)
    os.makedirs(item_save_path, exist_ok=True)
    tf.saved_model.save(item_model, item_save_path)

if __name__ == "__main__":
    train()