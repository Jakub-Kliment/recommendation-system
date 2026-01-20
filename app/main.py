import logging
import json
import redis
import asyncio
import subprocess
from contextlib import asynccontextmanager
import os
import sys
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from pydantic import BaseModel
from typing import List
import psycopg2
from dotenv import load_dotenv
from prometheus_fastapi_instrumentator import Instrumentator

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("recsys_api")

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_pipeline.db_connection import get_connection
from models.utils import USER_FEATURES, ITEM_FEATURES

load_dotenv()

user_model = None
redis_client = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global user_model, redis_client
    
    # Initialize Redis
    try:
        redis_host = os.getenv("REDIS_HOST", "localhost")
        redis_port = int(os.getenv("REDIS_PORT", 6379))
        redis_client = redis.Redis(host=redis_host, port=redis_port, db=0, decode_responses=True)
        await asyncio.to_thread(redis_client.ping)
        logger.info(f"Connected to Redis at {redis_host}:{redis_port}")
    except Exception as e:
        logger.warning(f"Could not connect to Redis: {e}. Caching will be disabled.")
        redis_client = None

    base_path = os.path.join(os.path.dirname(__file__), '../saved_models')
    
    # Find all subdirectories that look like timestamps
    try:
        if os.path.exists(base_path):
            subdirs = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))]
            subdirs.sort(reverse=True) 
        else:
            subdirs = []
            
        if not subdirs:
             logger.warning("No saved models found in saved_models/")
        else:
            latest_version = subdirs[0]
            model_path = os.path.join(base_path, latest_version, 'user_tower')
            logger.info(f"Loading User Tower model from version: {latest_version}")
            
            try:
                user_model = await asyncio.to_thread(tf.saved_model.load, model_path)
                logger.info("User tower model loaded successfully.")
            except Exception as e:
                logger.error(f"Error loading model from {model_path}: {e}")
                pass
    except Exception as e:
        logger.error(f"Error scanning for models: {e}")

    yield
    # Clean up resources if needed

app = FastAPI(title="Newsletter Recommender API", lifespan=lifespan)

# Instrument Prometheus
Instrumentator().instrument(app).expose(app)

class Recommendation(BaseModel):
    item_id: str
    title: str
    category: str
    score: float

class InteractionEvent(BaseModel):
    user_id: str
    item_id: str
    interaction_type: str
    duration: int = 0
    event_data: dict = None

@app.middleware("http")
async def log_requests(request: Request, call_next):
    logger.info(f"Incoming request: {request.method} {request.url}")
    response = await call_next(request)
    logger.info(f"Request completed: {response.status_code}")
    return response

@app.get("/health")
def health_check():
    return {"status": "ok"}

# -----------------------------------------------------------------------------
# Retraining Trigger
# -----------------------------------------------------------------------------

def _run_training_job():
    logger.info("Starting manual training job...")
    try:
        script_path = os.path.join(os.path.dirname(__file__), '../scripts/train.py')
        result = subprocess.run(['python3', script_path], capture_output=True, text=True)
        if result.returncode == 0:
            logger.info("Manual training completed successfully.")
            logger.info(result.stdout)
        else:
            logger.error("Manual training failed.")
            logger.error(result.stderr)
    except Exception as e:
        logger.error(f"Error executing manual training job: {e}")

@app.post("/admin/retrain")
async def trigger_retraining(background_tasks: BackgroundTasks):
    background_tasks.add_task(_run_training_job)
    logger.info("Received manual retraining request. Job queued in background.")
    return {"status": "training_started"}

# -----------------------------------------------------------------------------
# Interaction Tracking
# -----------------------------------------------------------------------------

def _save_interaction(event: InteractionEvent):
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO Interactions (user_id, item_id, interaction_type, duration, event_data, action_time)
            VALUES (%s, %s, %s, make_interval(secs => %s), %s, NOW())
        """, (
            event.user_id, 
            event.item_id, 
            event.interaction_type, 
            event.duration, 
            json.dumps(event.event_data) if event.event_data else None
        ))
        conn.commit()
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        cursor.close()
        conn.close()

@app.post("/track")
async def track(event: InteractionEvent):
    try:
        await asyncio.to_thread(_save_interaction, event)
        logger.info(f"Tracked interaction: {event.interaction_type} for user {event.user_id} on item {event.item_id}")
        return {"status": "captured"}
    except Exception as e:
        logger.error(f"Error saving interaction: {e}")
        raise HTTPException(status_code=500, detail="Failed to save interaction")

# -----------------------------------------------------------------------------
# Recommendation
# -----------------------------------------------------------------------------

def _fetch_user_profile(user_id: str):
    conn = get_connection()
    cursor = conn.cursor()
    try:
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
        return cursor.fetchone()
    finally:
        cursor.close()
        conn.close()

def _predict_user_embedding(inputs):
    global user_model
    try:
        query_vector = user_model(inputs)
    except Exception:
        # Fallback to signature
        concrete_func = user_model.signatures["serving_default"]
        # Pass as kwargs
        out_dict = concrete_func(**inputs)
        query_vector = out_dict[list(out_dict.keys())[0]]
    
    return query_vector.numpy()[0].tolist()

def _search_items(query_vector_list, k):
    conn = get_connection()
    cursor = conn.cursor()
    try:
        sql = """
        SELECT item_id, title, category, 1 - (item_retrieval_embedding <=> %s::vector) as similarity
        FROM Items
        ORDER BY item_retrieval_embedding <=> %s::vector
        LIMIT %s
        """
        cursor.execute(sql, (str(query_vector_list), str(query_vector_list), k))
        return cursor.fetchall()
    finally:
        cursor.close()
        conn.close()

@app.get("/recommend/{user_id}", response_model=List[Recommendation])
async def recommend(user_id: str, k: int = 10):
    if user_model is None:
        logger.error("Recommendation requested but model is not loaded.")
        raise HTTPException(status_code=500, detail="Model not loaded")

    # Check Cache
    cache_key = f"rec:{user_id}:{k}"
    if redis_client:
        try:
            cached_data = await asyncio.to_thread(redis_client.get, cache_key)
            if cached_data:
                logger.info(f"Cache Hit for user {user_id}")
                return json.loads(cached_data)
        except Exception as e:
            logger.warning(f"Redis error: {e}")

    try:
        # 1. Fetch User Profile
        result = await asyncio.to_thread(_fetch_user_profile, user_id)
        
        if not result:
            logger.warning(f"User not found: {user_id}")
            raise HTTPException(status_code=404, detail="User not found")
        
        # Unpack result
        user_emb_str, age, gender, region, visits, pref_cat, subscription, device = result
        
        # Parse embedding
        user_emb = np.fromstring(user_emb_str[1:-1], sep=",")
        
        # Prepare inputs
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
        
        # Populate dummy values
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

        # 2. Predict
        query_vector_list = await asyncio.to_thread(_predict_user_embedding, inputs)
        
        # 3. Search Items
        rows = await asyncio.to_thread(_search_items, query_vector_list, k)
        
        recommendations = []
        for row in rows:
            recommendations.append({
                "item_id": row[0],
                "title": row[1],
                "category": row[2],
                "score": float(row[3])
            })
        
        # Save to Cache
        if redis_client:
            try:
                await asyncio.to_thread(redis_client.setex, cache_key, 3600, json.dumps(recommendations))
            except Exception as e:
                logger.warning(f"Failed to cache result: {e}")

        logger.info(f"Served {len(recommendations)} recommendations for user {user_id} (Cache Miss)")
        return recommendations

    except HTTPException as ie:
        raise ie
    except Exception as e:
        logger.error(f"Error during recommendation for user {user_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))