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
    
    for feature in user_cat_features + item_cat_features:
        vocabularies[feature] = train_df[feature].unique().tolist()
        print(f"Feature '{feature}' vocabulary size: {len(vocabularies[feature])}")

    # Initialize User Model with vocabularies
    print("Initializing User Model...")
    user_model = UserModel(vocabularies=vocabularies)
    
    # Adapt Normalization layers
    print("Adapting numerical features...")
    user_model.adapt_numerical_features(train_df)
    
    # Initialize Item Model with vocabularies
    print("Initializing Item Model...")
    item_model = ItemModel(vocabularies=vocabularies)

    # Build TF Dataset
    train_ds = build_tf_dataset(batch_size=128)

    print("Preparing candidates...")
    items_df = load_items()
    
    # Convert dataframe to dictionary of numpy arrays for TF
    items_dict = dict(items_df)
    
    # Filter to only relevant columns to avoid None/unsupported types
    # item_tags_embedding is often None and causes issues
    valid_item_cols = {"item_id", "category", "lang", "item_embedding", "title"}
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
    model.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate=0.1))

    print("Starting training...")
    model.fit(train_ds, epochs=3)
    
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