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

## Deployment

1.  **Environment Setup:** Create a `.env` file with `POSTGRES_USER`, `POSTGRES_PASSWORD`, etc.
2.  **Start Stack:**
    ```bash
    docker build -t newsletter_app:prod .
    docker-compose -f docker-compose.prod.yml up -d
    ```
3.  **Run Tests:**
    ```bash
    ./run_tests.sh
    ```

## Architecture

The system uses a **Retrieval-only** flow:
1.  **User Tower** maps user features and history to a 128-dim vector.
2.  **Item Tower** maps item content to the same 128-dim space.
3.  **Indexing:** The Item Tower pre-computes vectors for all articles and stores them in Postgres.
4.  **Serving:** At request time, the User Tower generates a query vector, which is searched against the Postgres HNSW index using Cosine Similarity.