import logging
import json
import redis
import asyncio
import subprocess
from contextlib import asynccontextmanager
import os
import sys
import datetime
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

from data_pipeline.db_connection import get_db_cursor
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

    # Load Latest Model Version
    base_path = os.path.join(os.path.dirname(__file__), '../saved_models')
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
    with get_db_cursor(commit=True) as cursor:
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
# Recommendation Helpers
# -----------------------------------------------------------------------------

def _fetch_user_profile(user_id: str):
    with get_db_cursor() as cursor:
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

def _search_items(query_vector_list, limit, user_id):
    with get_db_cursor() as cursor:
        sql = """
        SELECT item_id, title, category, publish_date, 1 - (item_retrieval_embedding <=> %s::vector) as similarity
        FROM Items
        WHERE item_id NOT IN (
            SELECT item_id FROM Interactions WHERE user_id = %s
        )
        ORDER BY item_retrieval_embedding <=> %s::vector
        LIMIT %s
        """
        cursor.execute(sql, (str(query_vector_list), user_id, str(query_vector_list), limit))
        return cursor.fetchall()

def _get_trending_items(limit):
    """Fallback for cold-start users: Most popular items in last 7 days."""
    with get_db_cursor() as cursor:
        sql = """
        SELECT i.item_id, i.title, i.category, COUNT(int.interaction_id) as popularity
        FROM Items i
        JOIN Interactions int ON i.item_id = int.item_id
        WHERE int.action_time > NOW() - INTERVAL '7 days'
        GROUP BY i.item_id, i.title, i.category
        ORDER BY popularity DESC
        LIMIT %s
        """
        cursor.execute(sql, (limit,))
        rows = cursor.fetchall()
        
        results = []
        for row in rows:
            results.append({
                "item_id": row[0],
                "title": row[1],
                "category": row[2],
                "score": float(row[3]) 
            })
        return results

def _apply_recency_boost(candidates):
    """
    Boost score of recent items.
    Formula: score = score * (1 + boost_strength * decay)
    Decay: 1.0 at 0 days, 0.5 at 7 days -> decay_rate approx 0.1
    """
    now = datetime.datetime.now()
    
    boosted_candidates = []
    for row in candidates:
        # row: (item_id, title, category, publish_date, similarity)
        item_id, title, category, publish_date, similarity = row
        
        # Calculate age in days
        if publish_date:
            if isinstance(publish_date, str):
                try:
                    pub_dt = datetime.datetime.fromisoformat(publish_date)
                except ValueError:
                    pub_dt = now 
            else:
                pub_dt = publish_date
                
            age_days = (now - pub_dt).days
            age_days = max(0, age_days)
        else:
            age_days = 30 
            
        # Decay function: e^(-0.1 * days)
        decay = np.exp(-0.1 * age_days)
        boost_factor = 0.2 
        final_score = float(similarity) * (1 + boost_factor * decay)
        
        boosted_candidates.append({
            "item_id": item_id,
            "title": title,
            "category": category,
            "score": final_score
        })
        
    boosted_candidates.sort(key=lambda x: x["score"], reverse=True)
    return boosted_candidates

def _diversify_recommendations(candidates, k):
    """
    Applies a category diversity filter using Bounded Greedy Selection.
    """
    if not candidates:
        return []

    # Max items per category (e.g., 30% or at least 2)
    category_cap = max(2, int(k * 0.3))
    
    selected_items = []
    category_counts = {}
    skipped_items = []

    for item in candidates:
        cat = item["category"]
        if len(selected_items) >= k:
            break
            
        current_count = category_counts.get(cat, 0)
        if current_count < category_cap:
            selected_items.append(item)
            category_counts[cat] = current_count + 1
        else:
            skipped_items.append(item)
            
    # Backfill if we didn't reach K
    if len(selected_items) < k:
        remaining_slots = k - len(selected_items)
        selected_items.extend(skipped_items[:remaining_slots])
        
    return selected_items

# -----------------------------------------------------------------------------
# Recommendation Endpoint
# -----------------------------------------------------------------------------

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
        recommendations = []
        
        # 1. Fetch User Profile
        user_profile = await asyncio.to_thread(_fetch_user_profile, user_id)
        
        if not user_profile:
            logger.info(f"Cold-Start User {user_id}: Falling back to Trending items.")
            trending_candidates = await asyncio.to_thread(_get_trending_items, k * 2)
            recommendations = _diversify_recommendations(trending_candidates, k)
            
        else:
            # 2. Predict User Vector
            user_emb_str, age, gender, region, visits, pref_cat, subscription, device = user_profile
            user_emb = np.fromstring(user_emb_str[1:-1], sep=",")
            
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
            
            # Satisfy model signature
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

            query_vector_list = await asyncio.to_thread(_predict_user_embedding, inputs)
            
            # 3. Retrieval Phase
            candidate_limit = k * 4
            rows = await asyncio.to_thread(_search_items, query_vector_list, candidate_limit, user_id)
            
            # 4. Scoring Phase (Recency Boost)
            boosted_candidates = _apply_recency_boost(rows)
            
            # 5. Diversification Phase
            recommendations = _diversify_recommendations(boosted_candidates, k)
        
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
