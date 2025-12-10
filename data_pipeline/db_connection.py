import os
import psycopg2
import pandas as pd

def get_connection():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        database=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
        port=os.getenv("POSTGRES_PORT", "5432")
    )

def query(sql: str):
    connect = get_connection()
    df = pd.read_sql(sql, connect)
    connect.close()
    return df
