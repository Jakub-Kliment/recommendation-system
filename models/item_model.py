import tensorflow as tf

class ItemModel(tf.keras.Model):
    """
    Rich Item Tower that learns from:
    1. Categorical features (Category, Language)
    2. Pre-computed content embedding (Title/Description vector)
    """

    def __init__(self, vocabularies):
        super().__init__()
        
        self.string_lookups = {}
        self.embeddings = {}
        
        categorical_features = ["category", "lang"]
        
        for feature in categorical_features:
            vocab = vocabularies[feature]
            self.string_lookups[feature] = tf.keras.layers.StringLookup(
                vocabulary=vocab, mask_token=None
            )
            self.embeddings[feature] = tf.keras.layers.Embedding(
                input_dim=len(vocab) + 1,
                output_dim=16 # Fixed dim
            )

        self.dense_tower = tf.keras.Sequential([
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.Dense(128)
        ])

    def call(self, inputs):
        cat_embeddings = []
        for feature, lookup in self.string_lookups.items():
            idx = lookup(inputs[feature])
            emb = self.embeddings[feature](idx)
            cat_embeddings.append(emb)
            
        raw_embedding = inputs["item_embedding"]
        
        concat_inputs = tf.concat(cat_embeddings + [raw_embedding], axis=1)
        
        return self.dense_tower(concat_inputs)