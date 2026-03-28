#!/bin/bash
set -e

export POSTGRES_USER=${POSTGRES_USER:-user}
export POSTGRES_PASSWORD=${POSTGRES_PASSWORD:-password}
export POSTGRES_DB=${POSTGRES_DB:-newsletter}

echo "Running tests in Docker..."
docker compose -f docker-compose.prod.yml -f docker-compose.test.yml run --build --rm test_runner
