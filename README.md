# Recommendation Engine

Internal recommendation service.

## Key Features

*   **Two-Tower Architecture:** Deep learning models for User and Item embeddings, optimized for large-scale retrieval.
*   **Vector Search:** Sub-millisecond similarity search using PostgreSQL `pgvector` with HNSW indices.
*   **Async Inference:** Non-blocking API design using `asyncio.to_thread` for heavy model predictions.
*   **Production Caching:** Redis integration to cache recommendation results for active users.
*   **Observability:** Prometheus metrics (`/metrics`) and structured JSON logging.
*   **Automated Pipeline:** Scheduled daily retraining and indexing via a dedicated worker service.
*   **Scalable IDs:** Full support for String-based identifiers (UUIDs, CUIDs, Slugs).

## Tech Stack

*   **Framework:** FastAPI (Python 3.10)
*   **ML:** TensorFlow 2.15, TensorFlow Recommenders (TFRS)
*   **Database:** PostgreSQL 16 + `pgvector`
*   **Cache:** Redis
*   **Messaging:** Kafka
*   **Task Scheduling:** APScheduler
*   **Deployment:** Docker Compose

## API Endpoints

### 1. Get Recommendations
`GET /recommend/{user_id}?k=10`
Returns top-K recommended items for a user. Results are cached for 1 hour.

### 2. Track Interaction
`POST /track`
Ingest real-time user events (clicks, views, shares).
```json
{
  "user_id": "user_123",
  "item_id": "article_abc",
  "interaction_type": "click",
  "duration": 30,
  "event_data": {"source": "web"}
}
```

### 3. Manual Retrain
`POST /admin/retrain`
Triggers a background training job to update models with the latest interaction data.

### 4. System Health & Metrics
*   `GET /health`: Basic status check.
*   `GET /metrics`: Prometheus formatted performance data.

## Environment Configuration

Create a `.env` file in the root directory. The following variables are required:

### Database (PostgreSQL + pgvector)
*   `POSTGRES_USER`: Database username.
*   `POSTGRES_PASSWORD`: Database password.
*   `POSTGRES_DB`: Name of the database (default: `newsletter`).
*   `POSTGRES_HOST`: Database host (default: `db`).
*   `POSTGRES_PORT`: Database port (default: `5432`).

### Caching (Redis)
*   `REDIS_HOST`: Redis host (default: `cache`).
*   `REDIS_PORT`: Redis port (default: `6379`).

### Real-time Streaming (Kafka)
*   `KAFKA_HOST`: Kafka broker host (default: `kafka`).
*   `KAFKA_PORT`: Kafka broker port (default: `9092`).

### Model Serving (TensorFlow Serving)
*   `TFS_HOST`: TensorFlow Serving host (default: `tfs-retrieval`).
*   `TFS_PORT`: TensorFlow Serving gRPC port (default: `8500`).

## Deployment Instructions

### 1. Build and Launch
Build the API image and start all services (API, Worker, Database, Redis, Kafka, and TensorFlow Serving) using Docker Compose:

```bash
# Build the production image
docker build -t newsletter_app:prod .

# Start the stack in detached mode
docker-compose -f docker-compose.prod.yml up -d
```

### 2. Verify Deployment
Check that the services are healthy and monitoring for connections:

```bash
# Check API health
curl http://localhost:8000/health

# Monitor logs
docker-compose -f docker-compose.prod.yml logs -f
```

### 3. Initial Setup & Training
The scheduler runs daily at 02:00 AM. To manually populate the system or retrain immediately, run these commands:

```bash
# Trigger training inside the worker container
docker exec -it newsletter_worker_prod python scripts/train.py

# Trigger item indexing
docker exec -it newsletter_worker_prod python scripts/index_items.py
```

## Architecture

The system uses a **Retrieval-only** flow:
1.  **User Tower** maps user features and history to a 128-dim vector.
2.  **Item Tower** maps item content to the same 128-dim space.
3.  **Indexing:** The Item Tower pre-computes vectors for all articles and stores them in Postgres.
4.  **Serving:** At request time, the User Tower generates a query vector, which is searched against the Postgres HNSW index using Cosine Similarity.
