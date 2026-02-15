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
from dotenv import load_dotenv

load_dotenv()

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.user_model import UserModel
from models.item_model import ItemModel
from models.ranking_model import RankingModel
from data_pipeline.build_ranking_dataset import build_ranking_dataset_from_tfrecords

def train_ranker():
    data_dir = os.path.join(os.path.dirname(__file__), '../data/processed')
    metadata_path = os.path.join(data_dir, "metadata.json")
    tfrecord_path = os.path.join(data_dir, "ranking.tfrecord")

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
    
    # Save to a fixed path for TFS (Version 1)
    base_save_path = os.path.join(os.path.dirname(__file__), '../saved_models/ranking/1')
    if os.path.exists(base_save_path):
        import shutil
        shutil.rmtree(base_save_path)
    os.makedirs(base_save_path, exist_ok=True)
    
    print(f"Saving Ranking Model to {base_save_path}...")
    tf.saved_model.save(model, base_save_path)

if __name__ == "__main__":
    train_ranker()
