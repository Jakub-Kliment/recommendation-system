import numpy as np
from .db_connection import query


def load_interactions():
    sql = """
    SELECT
        interaction_id,
        user_id,
        item_id,
        interaction_type::text,
        action_time,
        duration,
        interaction_embedding
    FROM Interactions;
    """
    df = query(sql)
    df["interaction_embedding"] = df["interaction_embedding"].apply(
        lambda x: np.fromstring(x[1:-1], sep=",") if x else None
    )
    return df
