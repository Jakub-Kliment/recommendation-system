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
import pandas as pd
import tensorflow as tf
import grpc
from tensorflow_serving.apis import predict_pb2
from tensorflow_serving.apis import prediction_service_pb2_grpc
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

# Global Clients
retrieval_stub = None
ranking_stub = None
redis_client = None
grpc_channel = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global redis_client, retrieval_stub, ranking_stub, grpc_channel
    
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

    # Initialize gRPC Channel for TFS
    if retrieval_stub is None:
        try:
            tfs_host = os.getenv("TFS_HOST", "localhost")
            tfs_port = os.getenv("TFS_PORT", "8500")
            grpc_channel = grpc.insecure_channel(f"{tfs_host}:{tfs_port}")
            retrieval_stub = prediction_service_pb2_grpc.PredictionServiceStub(grpc_channel)
            ranking_stub = prediction_service_pb2_grpc.PredictionServiceStub(grpc_channel)
            logger.info(f"Connected to TFS gRPC at {tfs_host}:{tfs_port}")
        except Exception as e:
            logger.error(f"Failed to connect to TFS: {e}")

    yield
    
    if grpc_channel:
        grpc_channel.close()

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

def _fetch_user_history(user_id: str, n: int = 10):
    with get_db_cursor() as cursor:
        cursor.execute("""
            SELECT item_id 
            FROM Interactions 
            WHERE user_id = %s 
            ORDER BY action_time DESC 
            LIMIT %s
        """, (user_id, n))
        rows = cursor.fetchall()
        history = [row[0] for row in rows]
        # Pad with empty strings
        history = ([""] * (n - len(history))) + history
        return history

def _predict_user_embedding(inputs):
    """Calls TFS Retrieval model via gRPC."""
    if retrieval_stub is None:
        raise RuntimeError("retrieval_stub is not initialized")
        
    request = predict_pb2.PredictRequest()
    request.model_spec.name = 'user_tower'
    request.model_spec.signature_name = 'serving_default'
    
    for key, value in inputs.items():
        request.inputs[key].CopyFrom(tf.make_tensor_proto(value))
        
    response = retrieval_stub.Predict(request, timeout=2.0)
    
    if not response.outputs:
        raise RuntimeError("TFS returned empty outputs")
        
    output_key = list(response.outputs.keys())[0]
    return tf.make_ndarray(response.outputs[output_key])[0].tolist()

def _search_items(query_vector_list, limit, user_id):
    with get_db_cursor() as cursor:
        sql = """
        SELECT item_id, title, category, publish_date, lang, item_embedding, 1 - (item_retrieval_embedding <=> %s::vector) as similarity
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

def _rank_candidates(user_profile, user_history, candidates):
    """
    Re-scores candidates using the L2 Ranking Model via gRPC.
    """
    if not ranking_stub or not candidates:
        return candidates

    # Unpack User Profile
    user_emb_str, age, gender, region, visits, pref_cat, subscription, device = user_profile
    
    # Handle Nulls
    age = age if age is not None else 0
    visits = visits if visits is not None else 0
    gender = gender if gender is not None else ""
    region = region if region is not None else ""
    pref_cat = pref_cat if pref_cat is not None else ""
    subscription = subscription if subscription is not None else ""
    device = device if device is not None else ""
    
    user_emb = np.fromstring(user_emb_str[1:-1], sep=",")
    
    num_candidates = len(candidates)
    
    # Prepare User Features
    inputs = {
        "user_embedding": np.tile(user_emb, (num_candidates, 1)).astype(np.float32),
        "age": np.repeat(age, num_candidates).astype(np.int64),
        "gender": np.repeat(gender, num_candidates).astype(str),
        "region": np.repeat(region, num_candidates).astype(str),
        "visits": np.repeat(visits, num_candidates).astype(np.int64),
        "pref_cat": np.repeat(pref_cat, num_candidates).astype(str),
        "subscription": np.repeat(subscription, num_candidates).astype(str),
        "device": np.repeat(device, num_candidates).astype(str),
        "history": np.tile(user_history, (num_candidates, 1)).astype(str),
    }

    item_embeddings = []
    categories = []
    langs = []
    publish_dates = []
    
    for row in candidates:
        emb_str = row[5]
        if isinstance(emb_str, str):
             item_embeddings.append(np.fromstring(emb_str[1:-1], sep=","))
        else:
             item_embeddings.append(np.zeros(384))
             
        categories.append(row[2])
        langs.append(row[4] if row[4] else "en")
        
        p_date = row[3]
        if isinstance(p_date, (datetime.datetime, pd.Timestamp)):
            publish_dates.append(int(p_date.timestamp()))
        else:
            publish_dates.append(0)

    inputs["item_embedding"] = np.stack(item_embeddings).astype(np.float32)
    inputs["category"] = np.array(categories).astype(str)
    inputs["lang"] = np.array(langs).astype(str)
    inputs["publish_date"] = np.array(publish_dates).astype(np.int64)
    
    try:
        request = predict_pb2.PredictRequest()
        request.model_spec.name = 'ranking_model'
        request.model_spec.signature_name = 'serving_default'
        
        for key, value in inputs.items():
            request.inputs[key].CopyFrom(tf.make_tensor_proto(value))
            
        response = ranking_stub.Predict(request, timeout=5.0)
        
        click_scores = tf.nn.sigmoid(tf.make_ndarray(response.outputs["click_logits"])).numpy().flatten()
        read_scores = tf.nn.sigmoid(tf.make_ndarray(response.outputs["read_logits"])).numpy().flatten()
        share_scores = tf.nn.sigmoid(tf.make_ndarray(response.outputs["share_logits"])).numpy().flatten()
        
        # Weighted Utility Scoring
        W_CLICK = float(os.getenv("WEIGHT_CLICK", 0.3))
        W_READ = float(os.getenv("WEIGHT_READ", 0.4))
        W_SHARE = float(os.getenv("WEIGHT_SHARE", 0.3))
        
        ranked_candidates = []
        for i, row in enumerate(candidates):
            utility_score = (W_CLICK * click_scores[i]) + (W_READ * read_scores[i]) + (W_SHARE * share_scores[i])
            
            ranked_candidates.append({
                "item_id": row[0],
                "title": row[1],
                "category": row[2],
                "publish_date": str(row[3]), 
                "score": float(utility_score),
                "click_prob": float(click_scores[i]),
                "read_prob": float(read_scores[i]),
                "share_prob": float(share_scores[i]),
                "retrieval_score": float(row[6]) 
            })

        ranked_candidates.sort(key=lambda x: x["score"], reverse=True)
        return ranked_candidates

    except Exception as e:
        logger.error(f"Ranking failed: {e}")

        fallback = []
        for row in candidates:
            fallback.append({
                "item_id": row[0],
                "title": row[1],
                "category": row[2],
                "publish_date": str(row[3]),
                "score": float(row[6])
            })
        return fallback

def _apply_recency_boost(candidates):
    """
    Boost score of recent items.
    Formula: score = score * (1 + boost_strength * decay)
    Decay: 1.0 at 0 days, 0.5 at 7 days -> decay_rate approx 0.1
    """
    now = datetime.datetime.now()
    
    boosted_candidates = []
    for item in candidates:
        if isinstance(item, dict):
             item_id = item["item_id"]
             title = item["title"]
             category = item["category"]
             publish_date = item.get("publish_date")
             score = item["score"]
        else:
             item_id, title, category, publish_date, _, _, score = item
        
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
            
        decay = np.exp(-0.1 * age_days)
        boost_factor = 0.2 
        final_score = float(score) * (1 + boost_factor * decay)
        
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
    if retrieval_stub is None:
        logger.error("Recommendation requested but TFS connection is not established.")
        raise HTTPException(status_code=500, detail="TFS connection error")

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
        
        user_profile_task = asyncio.to_thread(_fetch_user_profile, user_id)
        user_history_task = asyncio.to_thread(_fetch_user_history, user_id)
        
        user_profile, user_history = await asyncio.gather(user_profile_task, user_history_task)
        
        if not user_profile:
            logger.info(f"Cold-Start User {user_id}: Falling back to Trending items.")
            trending_candidates = await asyncio.to_thread(_get_trending_items, k * 2)
            recommendations = _diversify_recommendations(trending_candidates, k)
            
        else:
            # 2. Predict User Vector (Retrieval Phase)
            user_emb_str, age, gender, region, visits, pref_cat, subscription, device = user_profile
            
            # Handle Nulls
            age = age if age is not None else 0
            visits = visits if visits is not None else 0
            gender = gender if gender is not None else ""
            region = region if region is not None else ""
            pref_cat = pref_cat if pref_cat is not None else ""
            subscription = subscription if subscription is not None else ""
            device = device if device is not None else ""

            user_emb = np.fromstring(user_emb_str[1:-1], sep=",").astype(np.float32)
            
            inputs = {
                "user_id": np.array([user_id], dtype=str),
                "user_embedding": np.expand_dims(user_emb, 0),
                "age": np.array([age], dtype=np.int64),
                "gender": np.array([gender], dtype=str),
                "region": np.array([region], dtype=str),
                "visits": np.array([visits], dtype=np.int64),
                "pref_cat": np.array([pref_cat], dtype=str),
                "subscription": np.array([subscription], dtype=str),
                "device": np.array([device], dtype=str),
                "history": np.array([user_history], dtype=str),
                # Dummy Item Features for Retrieval Signature
                "item_id": np.array([""], dtype=str),
                "category": np.array([""], dtype=str),
                "item_embedding": np.zeros((1, 384), dtype=np.float32),
                "lang": np.array([""], dtype=str),
                "publish_date": np.array([0], dtype=np.int64),
                "title": np.array([""], dtype=str),
            }
            
            required_features = {
                "age", "category", "device", "gender", "history", "item_embedding", 
                "lang", "pref_cat", "publish_date", "region", "subscription", 
                "title", "user_embedding", "user_id", "visits"
            }
            
            model_inputs = {k: v for k, v in inputs.items() if k in required_features}

            query_vector_list = await asyncio.to_thread(_predict_user_embedding, model_inputs)
            
            # 3. Retrieval Phase
            candidate_limit = k * 10
            rows = await asyncio.to_thread(_search_items, query_vector_list, candidate_limit, user_id)
            
            # 4. Ranking Phase
            ranked_candidates = await asyncio.to_thread(_rank_candidates, user_profile, user_history, rows)

            # 5. Scoring Phase (Recency Boost)
            boosted_candidates = _apply_recency_boost(ranked_candidates)
            
            # 6. Diversification Phase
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
