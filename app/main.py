import logging
import json
import redis
import asyncio
import subprocess
import time
from contextlib import asynccontextmanager
import os
import sys
import datetime
import numpy as np
import pandas as pd
import tensorflow as tf
import grpc
import hashlib
from tensorflow_serving.apis import predict_pb2
from tensorflow_serving.apis import prediction_service_pb2_grpc
from fastapi import FastAPI, HTTPException, Request, BackgroundTasks, Depends
from pydantic import BaseModel
from typing import List, Optional
from dotenv import load_dotenv
from prometheus_fastapi_instrumentator import Instrumentator
from kafka import KafkaProducer

# --- Gap 4: Structured JSON Logging ---
class JsonFormatter(logging.Formatter):
    def format(self, record):
        log_entry = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_entry)

logger = logging.getLogger("recsys_api")
handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logger.addHandler(handler)
logger.setLevel(logging.INFO)
# Disable propagation to avoid duplicate logs from basicConfig
logger.propagate = False

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_pipeline.db_connection import get_db_cursor
from app.services.model_registry import ModelRegistryService

load_dotenv()

# --- External Client Container ---

class RecsysContainer:
    def __init__(self):
        self.retrieval_stub = None
        self.ranking_stub = None
        self.redis_client = None
        self.kafka_producer = None
        self._channel = None
        self.registry = ModelRegistryService()

    def init_clients(self, retries=3):
        # --- Gap 2: Robust Resource Management ---
        # Initialize Redis
        for i in range(retries):
            try:
                r_host = os.getenv("REDIS_HOST", "localhost")
                r_port = int(os.getenv("REDIS_PORT", 6379))
                self.redis_client = redis.Redis(host=r_host, port=r_port, db=0, decode_responses=True, socket_timeout=2.0)
                self.redis_client.ping()
                logger.info(f"Connected to Redis at {r_host}")
                break
            except Exception as e:
                logger.warning(f"Redis connection attempt {i+1} failed: {e}")
                self.redis_client = None
                if i < retries - 1: time.sleep(1)

        # Initialize Kafka
        for i in range(retries):
            try:
                k_host = os.getenv("KAFKA_HOST", "localhost")
                k_port = os.getenv("KAFKA_PORT", "9092")
                self.kafka_producer = KafkaProducer(
                    bootstrap_servers=[f'{k_host}:{k_port}'],
                    value_serializer=lambda x: json.dumps(x).encode('utf-8'),
                    retries=3,
                    request_timeout_ms=5000
                )
                logger.info(f"Connected to Kafka at {k_host}")
                break
            except Exception as e:
                logger.error(f"Kafka connection attempt {i+1} failed: {e}")
                self.kafka_producer = None
                if i < retries - 1: time.sleep(1)

        # Initialize TFS gRPC
        try:
            t_host = os.getenv("TFS_HOST", "localhost")
            t_port = os.getenv("TFS_PORT", 8500)
            self._channel = grpc.insecure_channel(f"{t_host}:{t_port}")
            self.retrieval_stub = prediction_service_pb2_grpc.PredictionServiceStub(self._channel)
            self.ranking_stub = prediction_service_pb2_grpc.PredictionServiceStub(self._channel)
            logger.info(f"Initialized TFS gRPC stubs for {t_host}")
        except Exception as e:
            logger.critical(f"Failed to initialize TFS gRPC: {e}")
            self.retrieval_stub = self.ranking_stub = None

    def close(self):
        if self._channel: self._channel.close()
        if self.kafka_producer: self.kafka_producer.close()

    # --- Data & Model Methods (Injectable) ---
    def fetch_user_profile(self, user_id: str):
        # 1. Try Redis Feature Store first
        if self.redis_client:
            try:
                profile_json = self.redis_client.get(f"user:profile:{user_id}")
                if profile_json:
                    p = json.loads(profile_json)
                    return (p["embedding"], p["age"], p["gender"], p["region"], p["visits"], p["pref_cat"], p["subscription"], p["device"])
            except Exception as e:
                logger.warning(f"Redis profile fetch failed: {e}")

        # 2. Fallback to PostgreSQL
        with get_db_cursor() as cursor:
            cursor.execute("SELECT user_embedding, age, gender, region, visits, pref_cat, subscription, device FROM Users WHERE user_id = %s", (user_id,))
            row = cursor.fetchone()
            
            # 3. Hydrate Redis in background (Cache-Aside)
            if row and self.redis_client:
                try:
                    profile_data = {
                        "embedding": row[0], "age": row[1], "gender": row[2], "region": row[3],
                        "visits": row[4], "pref_cat": row[5], "subscription": row[6], "device": row[7]
                    }
                    self.redis_client.setex(f"user:profile:{user_id}", 86400, json.dumps(profile_data)) # 24h TTL
                except: pass
            return row

    def fetch_user_history(self, user_id: str, n: int = 10):
        # 1. Try Redis
        if self.redis_client:
            try:
                hist_json = self.redis_client.get(f"user:history:{user_id}")
                if hist_json:
                    history = json.loads(hist_json)[:n]
                    return ([""] * (n - len(history))) + history
            except: pass

        # 2. Fallback to DB
        with get_db_cursor() as cursor:
            cursor.execute("SELECT item_id FROM Interactions WHERE user_id = %s ORDER BY action_time DESC LIMIT %s", (user_id, n))
            history = [row[0] for row in cursor.fetchall()]
            
            # 3. Hydrate Redis
            if history and self.redis_client:
                try: self.redis_client.setex(f"user:history:{user_id}", 3600, json.dumps(history)) # 1h TTL
                except: pass
                
            return ([""] * (n - len(history))) + history

    def predict_user_embedding(self, inputs, stage='stable'):
        if self.retrieval_stub is None: raise RuntimeError("retrieval_stub is not initialized")
        
        # Resolve stage (stable/canary) to actual TFS version label
        version_label = self.registry.get_active_version("user_tower", stage)
        
        request = predict_pb2.PredictRequest()
        request.model_spec.name = 'user_tower'
        request.model_spec.version_label = version_label
        
        for key, value in inputs.items(): request.inputs[key].CopyFrom(tf.make_tensor_proto(value))
        response = self.retrieval_stub.Predict(request, timeout=2.0)
        if not response.outputs: raise RuntimeError("TFS returned empty outputs")
        return tf.make_ndarray(response.outputs[list(response.outputs.keys())[0]])[0].tolist()

    def search_items(self, query_vector_list, limit, user_id):
        with get_db_cursor() as cursor:
            # Use LEFT JOIN + NULL check (Anti-Join) for better performance than NOT IN subquery
            sql = """
            SELECT i.item_id, i.title, i.category, i.publish_date, i.lang, i.item_embedding, 
                   1 - (i.item_retrieval_embedding <=> %s::vector) as similarity
            FROM Items i
            LEFT JOIN Interactions int ON i.item_id = int.item_id AND int.user_id = %s
            WHERE int.interaction_id IS NULL
            ORDER BY i.item_retrieval_embedding <=> %s::vector LIMIT %s
            """
            cursor.execute(sql, (str(query_vector_list), user_id, str(query_vector_list), limit))
            return cursor.fetchall()

    def get_trending_items(self, limit):
        with get_db_cursor() as cursor:
            cursor.execute("""
                SELECT i.item_id, i.title, i.category, COUNT(int.interaction_id) as popularity
                FROM Items i JOIN Interactions int ON i.item_id = int.item_id
                WHERE int.action_time > NOW() - INTERVAL '7 days'
                GROUP BY i.item_id, i.title, i.category ORDER BY popularity DESC LIMIT %s
            """, (limit,))
            return [{"item_id": r[0], "title": r[1], "category": r[2], "score": float(r[3]), "publish_date": "None"} for r in cursor.fetchall()]

    def rank_candidates(self, user_profile, user_history, candidates, stage='stable'):
        if not candidates: return []
        
        # Fallback to returning candidates as dicts if ranking service is unavailable
        if self.ranking_stub is None:
            return [{"item_id": r[0], "title": r[1], "category": r[2], "publish_date": str(r[3]), "score": float(r[6])} for r in candidates]

        # Resolve stage to TFS version
        version_label = self.registry.get_active_version("ranking_model", stage)

        user_emb_str, age, gender, region, visits, pref_cat, subscription, device = user_profile
        try:
            user_emb = np.fromstring(user_emb_str[1:-1], sep=",").astype(np.float32)
            if user_emb.size == 0: raise ValueError("Empty user embedding")
        except Exception as e:
            logger.warning(f"Ranking failed due to user embedding parse error: {e}")
            return [{"item_id": r[0], "title": r[1], "category": r[2], "publish_date": str(r[3]), "score": float(r[6])} for r in candidates]

        num_candidates = len(candidates)
        rank_inputs = {
            "user_id": np.repeat(user_profile[0], 0), 
            "user_embedding": np.tile(user_emb, (num_candidates, 1)).astype(np.float32),
            "age": np.repeat(age or 0, num_candidates).astype(np.int64),
            "gender": np.repeat(str(gender or ""), num_candidates).astype(str),
            "region": np.repeat(str(region or ""), num_candidates).astype(str),
            "visits": np.repeat(visits or 0, num_candidates).astype(np.int64),
            "pref_cat": np.repeat(str(pref_cat or ""), num_candidates).astype(str),
            "subscription": np.repeat(str(subscription or ""), num_candidates).astype(str),
            "device": np.repeat(str(device or ""), num_candidates).astype(str),
            "history": np.tile(user_history, (num_candidates, 1)).astype(str),
        }
        item_embeddings, categories, langs, publish_dates = [], [], [], []
        for row in candidates:
            item_embeddings.append(np.fromstring(row[5][1:-1], sep=",") if isinstance(row[5], str) else np.zeros(384))
            categories.append(row[2]); langs.append(row[4] or "en")
            publish_dates.append(int(row[3].timestamp()) if isinstance(row[3], (datetime.datetime, pd.Timestamp)) else 0)
        rank_inputs.update({"item_embedding": np.stack(item_embeddings).astype(np.float32), "category": np.array(categories).astype(str),
                            "lang": np.array(langs).astype(str), "publish_date": np.array(publish_dates).astype(np.int64)})
        
        request = predict_pb2.PredictRequest()
        request.model_spec.name = 'ranking_model'
        request.model_spec.version_label = version_label
        for k, v in rank_inputs.items(): request.inputs[k].CopyFrom(tf.make_tensor_proto(v))
        
        response = self.ranking_stub.Predict(request, timeout=5.0)
        if not response.outputs: return candidates
        
        c_s = tf.nn.sigmoid(tf.make_ndarray(response.outputs["click_logits"])).numpy().flatten()
        r_s = tf.nn.sigmoid(tf.make_ndarray(response.outputs["read_logits"])).numpy().flatten()
        s_s = tf.nn.sigmoid(tf.make_ndarray(response.outputs["share_logits"])).numpy().flatten()
        ranked = []
        for i, row in enumerate(candidates):
            score = (0.3 * c_s[i]) + (0.4 * r_s[i]) + (0.3 * s_s[i])
            ranked.append({"item_id": row[0], "title": row[1], "category": row[2], "publish_date": str(row[3]), "score": float(score)})
        return sorted(ranked, key=lambda x: x["score"], reverse=True)

    def save_interaction(self, event):
        # 1. Save to DB (System of Record)
        with get_db_cursor(commit=True) as cursor:
            cursor.execute("""
                INSERT INTO Interactions (user_id, item_id, interaction_type, duration, event_data, experiment_group, action_time)
                VALUES (%s, %s, %s, make_interval(secs => %s), %s, %s, NOW())
            """, (event.user_id, event.item_id, event.interaction_type, event.duration, json.dumps(event.event_data), event.experiment_group))
            
        # 2. Publish to Kafka (Real-time Stream)
        if self.kafka_producer:
            try:
                self.kafka_producer.send('interactions', {
                    "user_id": event.user_id,
                    "item_id": event.item_id,
                    "interaction_type": event.interaction_type,
                    "timestamp": datetime.datetime.now().isoformat()
                })
            except Exception as e:
                logger.error(f"Kafka publish failed: {e}")

    def save_impression(self, user_id: str, item_ids: List[str], experiment_group: str):
        with get_db_cursor(commit=True) as cursor:
            cursor.execute("""
                INSERT INTO Impressions (user_id, item_ids, experiment_group, action_time)
                VALUES (%s, %s, %s, NOW())
            """, (user_id, item_ids, experiment_group))

container = RecsysContainer()
def get_container(): return container

# --- Models ---
class Recommendation(BaseModel):
    item_id: str; title: str; category: str; score: float; experiment_group: str = "control"
class InteractionEvent(BaseModel):
    user_id: str; item_id: str; interaction_type: str; duration: int = 0; event_data: dict = None; experiment_group: str = "control"

@asynccontextmanager
async def lifespan(app: FastAPI):
    container.init_clients()
    yield
    container.close()

app = FastAPI(title="Newsletter Recommender API", lifespan=lifespan)
Instrumentator().instrument(app).expose(app)

@app.get("/health")
def health_check(): return {"status": "ok"}

@app.post("/track")
async def track(event: InteractionEvent, deps: RecsysContainer = Depends(get_container)):
    try:
        await asyncio.to_thread(deps.save_interaction, event)
        return {"status": "captured"}
    except Exception as e:
        logger.error(f"Error saving interaction: {e}")
        raise HTTPException(status_code=500, detail="Failed to save interaction")

@app.get("/recommend/{user_id}", response_model=List[Recommendation])
async def recommend(user_id: str, k: int = 10, background_tasks: BackgroundTasks = None, deps: RecsysContainer = Depends(get_container)):
    if deps.retrieval_stub is None: raise HTTPException(status_code=500, detail="TFS connection error")

    group = _get_user_group(user_id)
    # Map experiment group to 'stage'
    stage = 'canary' if group == 'treatment' else 'stable' 
    if group == 'shadow': stage = 'stable' # Shadow gets stable but triggers canary in background

    cache_key = f"rec:{user_id}:{k}"
    
    if deps.redis_client:
        try:
            cached = await asyncio.to_thread(deps.redis_client.get, cache_key)
            if cached: return json.loads(cached)
        except: pass

    try:
        user_profile = await asyncio.to_thread(deps.fetch_user_profile, user_id)
        user_history = await asyncio.to_thread(deps.fetch_user_history, user_id)
        
        if not user_profile:
            recs = _diversify_recommendations(await asyncio.to_thread(deps.get_trending_items, k * 2), k)
        else:
            try:
                user_emb = np.fromstring(user_profile[0][1:-1], sep=",").astype(np.float32)
                if user_emb.size == 0: raise ValueError("Empty embedding")
            except Exception as e:
                logger.warning(f"Failed to parse user embedding for {user_id}, falling back to trending: {e}")
                return _diversify_recommendations(await asyncio.to_thread(deps.get_trending_items, k * 2), k)

            model_inputs = {
                "user_id": np.array([user_id], dtype=str), "user_embedding": np.expand_dims(user_emb, 0),
                "age": np.array([user_profile[1] or 0], dtype=np.int64), "gender": np.array([str(user_profile[2] or "")], dtype=str),
                "region": np.array([str(user_profile[3] or "")], dtype=str), "visits": np.array([user_profile[4] or 0], dtype=np.int64),
                "pref_cat": np.array([str(user_profile[5] or "")], dtype=str), "subscription": np.array([str(user_profile[6] or "")], dtype=str),
                "device": np.array([str(user_profile[7] or "")], dtype=str), "history": np.array([user_history], dtype=str),
                "item_id": np.array([""], dtype=str), "category": np.array([""], dtype=str), "item_embedding": np.zeros((1, 384), dtype=np.float32),
                "lang": np.array([""], dtype=str), "publish_date": np.array([0], dtype=np.int64), "title": np.array([""], dtype=str)
            }
            # Pass stage (stable/canary) instead of raw version label
            query_vector = await asyncio.to_thread(deps.predict_user_embedding, model_inputs, stage)
            rows = await asyncio.to_thread(deps.search_items, query_vector, k * 10, user_id)
            ranked = await asyncio.to_thread(deps.rank_candidates, user_profile, user_history, rows, stage)
            recs = _diversify_recommendations(_apply_recency_boost(ranked), k)

        for r in recs: r["experiment_group"] = group
        
        # Track impressions in background
        if background_tasks:
            item_ids = [r["item_id"] for r in recs]
            background_tasks.add_task(deps.save_impression, user_id, item_ids, group)

        if group == "shadow" and background_tasks and user_profile:
            background_tasks.add_task(_run_shadow_inference, deps, user_profile, user_history, model_inputs, rows)
        
        if deps.redis_client:
            try: await asyncio.to_thread(deps.redis_client.setex, cache_key, 3600, json.dumps(recs))
            except: pass
        return recs
    except Exception as e:
        logger.error(f"Recommend failed: {e}")
        msg = str(e)
        if "outputs" in msg or "RuntimeError" in msg or "initialized" in msg: raise HTTPException(status_code=500, detail=msg)
        raise HTTPException(status_code=500, detail="TFS connection error")

# --- Internal Helpers ---

def _get_user_group(user_id: str) -> str:
    hash_val = int(hashlib.md5(user_id.encode()).hexdigest(), 16) % 100
    if hash_val < 80: return "control"
    elif hash_val < 90: return "treatment"
    return "shadow"

def _apply_recency_boost(candidates: List[dict]):
    """Gap 3: Vectorized Recency Boosting using NumPy."""
    if not candidates: return []
    
    now = datetime.datetime.now()
    scores = np.array([float(c["score"]) for c in candidates])
    
    # Extract days since publication efficiently
    days_ago = []
    for c in candidates:
        try:
            pub_dt = datetime.datetime.fromisoformat(c["publish_date"]) if c.get("publish_date") and c["publish_date"] != "None" else now
            days_ago.append(max(0, (now - pub_dt).days))
        except:
            days_ago.append(0)
    
    days_ago = np.array(days_ago)
    # Apply exponential decay: boosted_score = score * (1 + 0.2 * e^(-0.1 * days))
    boost = 1.0 + 0.2 * np.exp(-0.1 * days_ago)
    final_scores = scores * boost
    
    for i, c in enumerate(candidates):
        c["score"] = float(final_scores[i])
        
    return sorted(candidates, key=lambda x: x["score"], reverse=True)

def _diversify_recommendations(candidates: List[dict], k: int):
    """Gap 3: Optimized Diversification logic."""
    if not candidates: return []
    
    # BBC-tier logic: Maximum 30% from the same category
    cap = max(2, int(k * 0.3))
    selected = []
    category_counts = {}
    
    # Single-pass selection
    for item in candidates:
        cat = item.get("category", "Unknown")
        count = category_counts.get(cat, 0)
        if count < cap:
            selected.append(item)
            category_counts[cat] = count + 1
        if len(selected) >= k:
            break
            
    # If we didn't reach K due to capping, fill with remaining items (already sorted)
    if len(selected) < k:
        already_selected_ids = {item["item_id"] for item in selected}
        for item in candidates:
            if item["item_id"] not in already_selected_ids:
                selected.append(item)
                if len(selected) >= k:
                    break
                    
    return selected[:k]

def _run_shadow_inference(deps, user_profile, user_history, inputs, rows):
    try:
        # Shadow users always run on canary for the background comparison
        deps.predict_user_embedding(inputs, stage='canary')
        deps.rank_candidates(user_profile, user_history, rows, stage='canary')
    except Exception as e:
        logger.error(f"Shadow failed: {e}")
