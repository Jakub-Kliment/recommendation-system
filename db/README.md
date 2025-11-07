# Database

- Database for recommendation system

## PostgreSQL

- For now, uses PostgreSQL as a relational database with Vectors

## Docker

- For local testing uses docker container

## Usage

- Create a .env file with:

```dosini
POSTGRES_USER=user
POSTGRES_PASSWORD=password
POSTGRES_DB=db_name
```

- Then run:

```bash
docker-compose
```

- To interact with the database:

```bash
psql -h localhost -p 5432 -U $POSTGRES_USER -d $POSTGRES_DB
```