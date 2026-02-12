import tensorflow as tf
import tensorflow_recommenders as tfrs

class RankingModel(tfrs.Model):
    def __init__(self, user_model, item_model):
        super().__init__()
        self.user_model = user_model
        self.item_model = item_model
        
        # Shared Layers
        self.shared_layers = tf.keras.Sequential([
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(64, activation="relu"),
        ])
        
        # Task-specific Heads
        self.click_head = tf.keras.layers.Dense(1)
        self.read_head = tf.keras.layers.Dense(1)
        self.share_head = tf.keras.layers.Dense(1)
        
        # Tasks
        self.click_task = tfrs.tasks.Ranking(
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
            metrics=[tf.keras.metrics.AUC(from_logits=True, name="click_auc")]
        )
        self.read_task = tfrs.tasks.Ranking(
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
            metrics=[tf.keras.metrics.AUC(from_logits=True, name="read_auc")]
        )
        self.share_task = tfrs.tasks.Ranking(
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
            metrics=[tf.keras.metrics.AUC(from_logits=True, name="share_auc")]
        )

    def call(self, features):
        user_embeddings = self.user_model(features)
        item_embeddings = self.item_model(features)
        
        combined_features = tf.concat([user_embeddings, item_embeddings], axis=1)
        shared_output = self.shared_layers(combined_features)
        
        return {
            "click_logits": self.click_head(shared_output),
            "read_logits": self.read_head(shared_output),
            "share_logits": self.share_head(shared_output),
        }

    def compute_loss(self, features, training=True):
        if isinstance(features, tuple):
            inputs, labels = features
        else:
            inputs = features
            labels = features 
            
        predictions = self(inputs)
        
        click_loss = self.click_task(labels=labels["click_label"], predictions=predictions["click_logits"])
        read_loss = self.read_task(labels=labels["read_label"], predictions=predictions["read_logits"])
        share_loss = self.share_task(labels=labels["share_label"], predictions=predictions["share_logits"])
        
        # Combine losses (Weighted Optimization)
        # Weights: Click (1.0), Read (1.5), Share (2.0)
        return click_loss + (1.5 * read_loss) + (2.0 * share_loss)

