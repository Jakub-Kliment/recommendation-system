import os
import sys
import json
import redis
import logging
from kafka import KafkaConsumer
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("kafka_consumer")

def consume_stream():
    r_host = os.getenv("REDIS_HOST", "localhost")
    r_port = int(os.getenv("REDIS_PORT", 6379))
    r = redis.Redis(host=r_host, port=r_port, db=0, decode_responses=True)
    
    kafka_host = os.getenv("KAFKA_HOST", "localhost")
    kafka_port = os.getenv("KAFKA_PORT", "9092")
    
    logger.info(f"Connecting to Kafka at {kafka_host}:{kafka_port}...")
    
    try:
        consumer = KafkaConsumer(
            'interactions',
            bootstrap_servers=[f'{kafka_host}:{kafka_port}'],
            auto_offset_reset='latest',
            enable_auto_commit=True,
            group_id='recsys-group',
            value_deserializer=lambda x: json.loads(x.decode('utf-8'))
        )
    except Exception as e:
        logger.error(f"Failed to connect to Kafka: {e}")
        return

    logger.info("Listening for interaction events...")
    
    for message in consumer:
        event = message.value
        user_id = event.get("user_id")
        item_id = event.get("item_id")
        
        if user_id and item_id:
            # Update Redis History (Real-Time)
            key = f"user:history:{user_id}"
            try:
                # Get current history
                hist_json = r.get(key)
                if hist_json:
                    history = json.loads(hist_json)
                else:
                    history = []
                
                # Prepend new item (Dedup if needed, simplified here)
                if item_id not in history:
                    history.insert(0, item_id)
                    history = history[:20] # Keep max 20
                    
                    r.setex(key, 3600 * 24, json.dumps(history))
                    logger.info(f"Updated history for user {user_id}: +{item_id}")
            except Exception as e:
                logger.error(f"Error updating Redis for {user_id}: {e}")

if __name__ == "__main__":
    consume_stream()
