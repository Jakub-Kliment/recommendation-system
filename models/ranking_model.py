import tensorflow as tf
import tensorflow_recommenders as tfrs

class RankingModel(tfrs.Model):
    def __init__(self, user_model, item_model):
        super().__init__()
        self.user_model = user_model
        self.item_model = item_model
        
        self.ranking_layers = tf.keras.Sequential([
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(1)
        ])
        
        self.task = tfrs.tasks.Ranking(
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
            metrics=[tf.keras.metrics.RootMeanSquaredError(), tf.keras.metrics.AUC(from_logits=True)]
        )

    def call(self, features):
        user_embeddings = self.user_model(features)
        
        item_embeddings = self.item_model(features)
        combined_features = tf.concat([user_embeddings, item_embeddings], axis=1)
        return self.ranking_layers(combined_features)

    def compute_loss(self, features, training=True):
        labels = features.pop("label")
        
        rating_predictions = self(features)
        return self.task(labels=labels, predictions=rating_predictions)
