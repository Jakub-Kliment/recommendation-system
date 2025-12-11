import tensorflow as tf

class ItemModel(tf.keras.Model):
    """
    Item model that takes an item's precomputed embedding (384-dim)
    and projects it into a trainable 128-dim retrieval space.
    """

    def __init__(self):
        super().__init__()
        self.projection = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(128, activation="relu"),
            ],
            name="item_projection",
        )

    def call(self, inputs):
        return self.projection(inputs["item_embedding"])