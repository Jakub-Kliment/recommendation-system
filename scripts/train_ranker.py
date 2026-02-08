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

def train_ranker():
    print("Loading data for Ranking...")
    train_df = build_training_dataframe()
    
    vocabularies = {}
    user_cat_features = ["gender", "region", "pref_cat", "subscription", "device"]
    item_cat_features = ["category", "lang"]
    
    # Add item_id for sequential modeling
    vocabularies["item_id"] = train_df["item_id"].unique().tolist()
    
    for feature in user_cat_features + item_cat_features:
        vocabularies[feature] = train_df[feature].unique().tolist()
        print(f"Feature '{feature}' vocabulary size: {len(vocabularies[feature])}")

    print("Initializing Models...")
    user_model = UserModel(vocabularies=vocabularies)
    user_model.adapt_numerical_features(train_df)
    
    item_model = ItemModel(vocabularies=vocabularies)
    item_model.adapt_numerical_features(train_df)

    print("Building Ranking Dataset (with Negatives)...")
    train_ds = build_ranking_dataset(negatives_per_positive=10, batch_size=128)
    
    # Split Train/Test (80/20 Split)
    ds_unbatched = train_ds.unbatch()
    
    test_ds = ds_unbatched.enumerate().filter(lambda x, y: x % 5 == 0).map(lambda x, y: y).batch(128)
    train_ds = ds_unbatched.enumerate().filter(lambda x, y: x % 5 != 0).map(lambda x, y: y).batch(128)

    model = RankingModel(user_model, item_model)
    model.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate=0.001))

    epochs = int(os.getenv("RANKING_EPOCHS", 5))
    print(f"Starting Ranking Training for {epochs} epochs...")
    model.fit(train_ds, epochs=epochs, validation_data=test_ds)
    
    # Save
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    base_save_path = os.path.join(os.path.dirname(__file__), f'../saved_models/{timestamp}_ranker')
    os.makedirs(base_save_path, exist_ok=True)
    
    print(f"Saving Ranking Model to {base_save_path}...")
    tf.saved_model.save(model, base_save_path)

if __name__ == "__main__":
    train_ranker()
