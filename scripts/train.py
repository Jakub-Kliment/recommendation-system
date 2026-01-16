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
from data_pipeline.build_dataset import build_tf_dataset
from data_pipeline.load_items import load_items

def train():
    print("Loading data...")
    train_ds = build_tf_dataset(batch_size=128)
    
    user_model = UserModel()
    item_model = ItemModel()

    print("Preparing candidates...")
    items_df = load_items()
    
    
    item_embeddings = np.stack(items_df["item_embedding"].values)
    items_ds = tf.data.Dataset.from_tensor_slices({"item_embedding": item_embeddings})
    
    task = tfrs.tasks.Retrieval(
        metrics=tfrs.metrics.FactorizedTopK(
            candidates=items_ds.batch(128).map(item_model)
        )
    )

    model = RetrievalModel(user_model, item_model, task)
    model.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate=0.1))

    print("Starting training...")
    model.fit(train_ds, epochs=3)
    
    base_save_path = os.path.join(os.path.dirname(__file__), '../saved_models')
    os.makedirs(base_save_path, exist_ok=True)
    
    print("Saving User Tower...")
    user_save_path = os.path.join(base_save_path, 'user_tower')
    tf.saved_model.save(user_model, user_save_path)
    
    print("Saving Item Tower...")
    item_save_path = os.path.join(base_save_path, 'item_tower')
    tf.saved_model.save(item_model, item_save_path)
    
    print(f"Models saved to {base_save_path}")

if __name__ == "__main__":
    train()