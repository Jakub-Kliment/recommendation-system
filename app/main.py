from contextlib import asynccontextmanager
import os
import sys
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import psycopg2
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_pipeline.db_connection import get_connection
from models.utils import USER_FEATURES, ITEM_FEATURES

load_dotenv()

user_model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global user_model
    model_path = os.path.join(os.path.dirname(__file__), '../saved_models/user_tower')
    try:
        user_model = tf.saved_model.load(model_path)
        print("User tower model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        pass
    yield
    # Clean up resources if needed

app = FastAPI(title="Newsletter Recommender API", lifespan=lifespan)

class Recommendation(BaseModel):
    item_id: int
    title: str
    category: str
    score: float

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/recommend/{user_id}", response_model=List[Recommendation])
def recommend(user_id: int, k: int = 10):
    if user_model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    conn = get_connection()
    cursor = conn.cursor()

    try:
        # Fetch full user profile
        cursor.execute("""
            SELECT 
                user_embedding, 
                age, 
                gender, 
                region, 
                visits, 
                pref_cat, 
                subscription, 
                device 
            FROM Users 
            WHERE user_id = %s
        """, (user_id,))
        
        result = cursor.fetchone()
        
        if not result:
            raise HTTPException(status_code=404, detail="User not found")
        
        # Unpack result
        user_emb_str, age, gender, region, visits, pref_cat, subscription, device = result
        
        # Parse embedding
        user_emb = np.fromstring(user_emb_str[1:-1], sep=",")
        
        # Prepare inputs with dummy values for unused features to match SavedModel signature
        inputs = {
            "user_embedding": tf.convert_to_tensor([user_emb], dtype=tf.float32),
            "age": tf.convert_to_tensor([age], dtype=tf.int64),
            "gender": tf.convert_to_tensor([gender], dtype=tf.string),
            "region": tf.convert_to_tensor([region], dtype=tf.string),
            "visits": tf.convert_to_tensor([visits], dtype=tf.int64),
            "pref_cat": tf.convert_to_tensor([pref_cat], dtype=tf.string),
            "subscription": tf.convert_to_tensor([subscription], dtype=tf.string),
            "device": tf.convert_to_tensor([device], dtype=tf.string),
        }
        
        # Populate dummy values for remaining User features (e.g. user_id, timestamps) 
        # and Item features required by the SavedModel signature
        for features_dict in [USER_FEATURES, ITEM_FEATURES]:
            for key in features_dict:
                if key in inputs:
                    continue
                
                if key == "item_embedding":
                     inputs[key] = tf.zeros((1, 384), dtype=tf.float32)
                elif features_dict[key] == tf.string:
                    inputs[key] = tf.constant([""], dtype=tf.string)
                else:
                    inputs[key] = tf.constant([0], dtype=tf.int64)

        try:
            query_vector = user_model(inputs)
        except Exception:
            # Fallback to signature
            concrete_func = user_model.signatures["serving_default"]
            # Pass as kwargs
            out_dict = concrete_func(**inputs)
            query_vector = out_dict[list(out_dict.keys())[0]]
        
        query_vector_list = query_vector.numpy()[0].tolist()
        
        sql = """
        SELECT item_id, title, category, 1 - (item_retrieval_embedding <=> %s::vector) as similarity
        FROM Items
        ORDER BY item_retrieval_embedding <=> %s::vector
        LIMIT %s
        """
        cursor.execute(sql, (str(query_vector_list), str(query_vector_list), k))
        rows = cursor.fetchall()
        
        recommendations = []
        for row in rows:
            recommendations.append({
                "item_id": row[0],
                "title": row[1],
                "category": row[2],
                "score": float(row[3])
            })
            
        return recommendations

    except HTTPException as ie:
        raise ie
    except Exception as e:
        print(f"Error during recommendation: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        cursor.close()
        conn.close()
