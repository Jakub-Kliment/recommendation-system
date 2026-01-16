import tensorflow as tf
import tensorflow_recommenders as tfrs

class RetrievalModel(tfrs.Model):
    def __init__(self, user_model, item_model, task):
        super().__init__()
        self.user_model = user_model
        self.item_model = item_model
        self.task = task

    def compute_loss(self, features, training=True):
        if isinstance(features, tuple):
            features = features[0]
            
        user_embeddings = self.user_model(features)
        item_embeddings = self.item_model(features)
        return self.task(user_embeddings, item_embeddings)
