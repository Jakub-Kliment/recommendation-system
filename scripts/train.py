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

def train():
    print("Loading data...")
    # Load raw dataframe for feature extraction
    train_df = build_training_dataframe()
    
    # Compute vocabularies for categorical features (User + Item)
    vocabularies = {}
    user_cat_features = ["gender", "region", "pref_cat", "subscription", "device"]
    item_cat_features = ["category", "lang"]
    
    # Add item_id to vocabularies for sequential modeling
    vocabularies["item_id"] = train_df["item_id"].unique().tolist()
    
    for feature in user_cat_features + item_cat_features:
        vocabularies[feature] = train_df[feature].unique().tolist()
        print(f"Feature '{feature}' vocabulary size: {len(vocabularies[feature])}")

    print("Initializing User Model...")
    user_model = UserModel(vocabularies=vocabularies)
    
    print("Adapting numerical features...")
    user_model.adapt_numerical_features(train_df)
    
    print("Initializing Item Model...")
    item_model = ItemModel(vocabularies=vocabularies)
    
    print("Adapting item numerical features...")
    item_model.adapt_numerical_features(train_df)

    train_ds = build_tf_dataset(batch_size=128)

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
        
    items_ds = tf.data.Dataset.from_tensor_slices(items_dict)
    
    task = tfrs.tasks.Retrieval(
        metrics=tfrs.metrics.FactorizedTopK(
            candidates=items_ds.batch(128).map(item_model)
        )
    )

    model = RetrievalModel(user_model, item_model, task)
    model.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate=0.01))

    epochs = int(os.getenv("RETRIEVAL_EPOCHS", 3))
    print(f"Starting training for {epochs} epochs...")
    model.fit(train_ds, epochs=epochs)
    
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    base_save_path = os.path.join(os.path.dirname(__file__), f'../saved_models/{timestamp}')
    os.makedirs(base_save_path, exist_ok=True)
    
    print(f"Saving User Tower to version {timestamp}...")
    user_save_path = os.path.join(base_save_path, 'user_tower')
    tf.saved_model.save(user_model, user_save_path)
    
    print(f"Saving Item Tower to version {timestamp}...")
    item_save_path = os.path.join(base_save_path, 'item_tower')
    tf.saved_model.save(item_model, item_save_path)
    
    print(f"Models saved to {base_save_path}")

if __name__ == "__main__":
    train()