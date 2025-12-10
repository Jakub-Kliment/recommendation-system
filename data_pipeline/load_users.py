import numpy as np
from .db_connection import query

def load_users():
    sql = """
    SELECT 
        user_id,
        age,
        gender::text,
        region,
        visits,
        pref_cat,
        subscription::text,
        created_at,
        last_visit,
        device::text,
        user_embedding
    FROM Users;
    """
    df = query(sql)
    df["user_embedding"] = df["user_embedding"].apply(
        lambda x: np.fromstring(x[1:-1], sep=",") if x else None
    )
    return df
