import os
import sys
import json
import redis
import logging
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_pipeline.db_connection import query_stream, query

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("feature_store_hydration")

def hydrate():
    r_host = os.getenv("REDIS_HOST", "localhost")
    r_port = int(os.getenv("REDIS_PORT", 6379))
    r = redis.Redis(host=r_host, port=r_port, db=0, decode_responses=True)
    
    try:
        r.ping()
        logger.info(f"Connected to Redis at {r_host}:{r_port}")
    except Exception as e:
        logger.error(f"Could not connect to Redis: {e}")
        sys.exit(1)

    # 1. Hydrate User Profiles
    logger.info("Hydrating User Profiles...")
    sql_users = "SELECT user_id, user_embedding::text, age, gender::text, region, visits, pref_cat, subscription::text, device::text FROM Users"
    
    count = 0
    for chunk in query_stream(sql_users, chunk_size=1000):
        pipe = r.pipeline()
        for _, row in chunk.iterrows():
            profile_data = {
                "embedding": row["user_embedding"], # Stored as string
                "age": row["age"],
                "gender": row["gender"],
                "region": row["region"],
                "visits": row["visits"],
                "pref_cat": row["pref_cat"],
                "subscription": row["subscription"],
                "device": row["device"]
            }
            pipe.setex(f"user:profile:{row['user_id']}", 86400, json.dumps(profile_data))
            count += 1
        pipe.execute()
        logger.info(f"Loaded {count} profiles...")

    # 2. Hydrate User History (Latest 20 items per user)
    logger.info("Hydrating User Histories...")
    sql_history = """
        SELECT user_id, array_agg(item_id ORDER BY action_time DESC) as history
        FROM (
            SELECT user_id, item_id, action_time 
            FROM Interactions 
            ORDER BY user_id, action_time DESC
        ) t
        GROUP BY user_id
    """
    # Note: For massive scale, we'd stream this too, but for now array_agg is fine
    history_data = query(sql_history)
    
    pipe = r.pipeline()
    for _, row in tqdm(history_data.iterrows(), total=len(history_data)):
        # Store latest 20
        hist = list(row["history"])[:20]
        pipe.setex(f"user:history:{row['user_id']}", 3600 * 24, json.dumps(hist))
        if _ % 1000 == 0:
            pipe.execute()
            pipe = r.pipeline()
    pipe.execute()

    logger.info("Feature Store Hydration Complete.")

if __name__ == "__main__":
    hydrate()
