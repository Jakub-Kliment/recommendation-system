import os
import sys
import tensorflow as tf
import numpy as np
from dotenv import load_dotenv

load_dotenv()

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.user_model import UserModel
from models.item_model import ItemModel
from models.ranking_model import RankingModel
from data_pipeline.build_ranking_dataset import build_ranking_dataset
from data_pipeline.build_dataset import build_training_dataframe

import os
import sys
import tensorflow as tf
import numpy as np
import json
import datetime
from dotenv import load_dotenv

load_dotenv()

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.user_model import UserModel
from models.item_model import ItemModel
from models.ranking_model import RankingModel
from data_pipeline.build_ranking_dataset import build_ranking_dataset_from_tfrecords

def validate_training_data(data_dir, tfrecord_path):
    """Gap 1: Ensure TFRecords and Metadata exist and are valid."""
    metadata_path = os.path.join(data_dir, "metadata.json")
    if not os.path.exists(metadata_path): return False
    if not os.path.exists(tfrecord_path) or os.path.getsize(tfrecord_path) == 0: return False
    try:
        with open(metadata_path, "r") as f:
            meta = json.load(f)
            if "vocabularies" not in meta or "stats" not in meta: return False
    except: return False
    return True

def train_ranker():
    data_dir = os.path.join(os.path.dirname(__file__), '../data/processed')
    tfrecord_path = os.path.join(data_dir, "ranking.tfrecord")
    metadata_path = os.path.join(data_dir, "metadata.json")

    # --- Gap 1: Data Safety Check ---
    if not validate_training_data(data_dir, tfrecord_path):
        print("Ranking Training aborted due to invalid data.")
        sys.exit(1)

    print(f"Loading metadata from {metadata_path}...")
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    
    vocabularies = metadata["vocabularies"]
    stats = metadata["stats"]

    print("Initializing Models...")
    user_model = UserModel(vocabularies=vocabularies)
    user_model.set_stats(stats)
    
    item_model = ItemModel(vocabularies=vocabularies)
    item_model.set_stats(stats)

    print(f"Loading Ranking Dataset from {tfrecord_path}...")
    train_ds = build_ranking_dataset_from_tfrecords(tfrecord_path, batch_size=128)
    
    # Split Train/Test (80/20 Split)
    # Note: For production, we'd ideally have separate TFRecords for train/test
    ds_unbatched = train_ds.unbatch()
    
    test_ds = ds_unbatched.enumerate().filter(lambda x, y: x % 5 == 0).map(lambda x, y: y).batch(128)
    train_ds = ds_unbatched.enumerate().filter(lambda x, y: x % 5 != 0).map(lambda x, y: y).batch(128)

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
        model = RankingModel(user_model, item_model)
        model.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate=0.001))

    epochs = int(os.getenv("RANKING_EPOCHS", 5))
    print(f"Starting Ranking Training for {epochs} epochs...")
    model.fit(train_ds, epochs=epochs, validation_data=test_ds)
    
    # Save to a versioned path for atomic TFS updates
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_save_dir = os.path.join(os.path.dirname(__file__), '../saved_models', f"{timestamp}_ranker")
    os.makedirs(base_save_dir, exist_ok=True)
    
    ranking_save_path = os.path.join(base_save_dir, 'ranking_model', '1')
    
    print(f"Saving Ranking Model to {ranking_save_path}...")
    tf.saved_model.save(model, ranking_save_path)
    
    print(f"Ranking Training Complete. Model saved in {base_save_dir}")


if __name__ == "__main__":
    train_ranker()
