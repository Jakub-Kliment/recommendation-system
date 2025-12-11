import tensorflow as tf

class UserModel(tf.keras.Model):
    """
    User model that takes a user's precomputed embedding (384-dim)
    and projects it into a trainable 128-dim retrieval space.
    """

    def __init__(self):
        super().__init__()
        self.projection = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(128, activation="relu"),
            ],
            name="user_projection",
        )

    def call(self, inputs):
        return self.projection(inputs["user_embedding"])
