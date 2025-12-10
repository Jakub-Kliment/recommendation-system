import numpy as np
from .db_connection import query


def load_items():
    sql = """
    SELECT
        item_id,
        category,
        title,
        publish_date,
        last_modification,
        lang,
        item_embedding,
        item_tags_embedding
    FROM Items;
    """
    df = query(sql)
    df["item_embedding"] = df["item_embedding"].apply(
        lambda x: np.fromstring(x[1:-1], sep=",") if x else None
    )
    df["item_tags_embedding"] = df["item_tags_embedding"].apply(
        lambda x: np.fromstring(x[1:-1], sep=",") if x else None
    )
    return df
