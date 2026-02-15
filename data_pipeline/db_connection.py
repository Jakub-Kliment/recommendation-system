import os
import psycopg2
from psycopg2 import pool
import pandas as pd
from sqlalchemy import create_engine
from contextlib import contextmanager
import threading

_pool = None
_engine = None
_pool_lock = threading.Lock()

def init_db_pool():
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                try:
                    _pool = psycopg2.pool.ThreadedConnectionPool(
                        minconn=1,
                        maxconn=20,
                        host=os.getenv("POSTGRES_HOST", "localhost"),
                        database=os.getenv("POSTGRES_DB"),
                        user=os.getenv("POSTGRES_USER"),
                        password=os.getenv("POSTGRES_PASSWORD"),
                        port=os.getenv("POSTGRES_PORT", "5432")
                    )
                    print("Database connection pool created.")
                except Exception as e:
                    print(f"Error creating connection pool: {e}")
                    raise e

def get_engine():
    global _engine
    if _engine is None:
        user = os.getenv("POSTGRES_USER")
        password = os.getenv("POSTGRES_PASSWORD")
        host = os.getenv("POSTGRES_HOST", "localhost")
        port = os.getenv("POSTGRES_PORT", "5432")
        db = os.getenv("POSTGRES_DB")
        url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"
        _engine = create_engine(url, pool_size=10, max_overflow=20)
    return _engine

def query(sql: str):
    engine = get_engine()
    return pd.read_sql(sql, engine)

def query_stream(sql: str, chunk_size: int = 10000):
    """
    Executes a query and yields dataframes in chunks using a server-side cursor.
    """
    if _pool is None:
        init_db_pool()
    
    conn = _pool.getconn()
    # Unique cursor name for server-side processing
    cursor_name = f"recsys_stream_{threading.get_ident()}_{os.urandom(4).hex()}"
    
    try:
        # We need a named cursor for server-side cursors in psycopg2
        with conn.cursor(name=cursor_name) as cursor:
            cursor.execute(sql)
            colnames = [desc[0] for desc in cursor.description]
            while True:
                rows = cursor.fetchmany(chunk_size)
                if not rows:
                    break
                yield pd.DataFrame(rows, columns=colnames)
    finally:
        _pool.putconn(conn)

@contextmanager
def get_db_connection():
    if _pool is None:
        init_db_pool()
    
    conn = _pool.getconn()
    try:
        yield conn
    finally:
        _pool.putconn(conn)

@contextmanager
def get_db_cursor(commit=False):
    """
    Yields a cursor from a pooled connection.
    If commit=True, commits transaction on success.
    Always rolls back on error and returns connection to pool.
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()
        try:
            yield cursor
            if commit:
                conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            cursor.close()
