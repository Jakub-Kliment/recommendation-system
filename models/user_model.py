import tensorflow as tf

class UserModel(tf.keras.Model):
    """
    Rich User Tower that learns from:
    1. Numerical features (Age, Visits)
    2. Categorical features (Gender, Region, etc.)
    3. Pre-computed content embedding (History vector)
    """

    def __init__(self, vocabularies):
        super().__init__()
        
        # 1. Numerical Features
        self.age_normalization = tf.keras.layers.Normalization(axis=None)
        self.visits_normalization = tf.keras.layers.Normalization(axis=None)

        # 2. Categorical Features
        self.string_lookups = {}
        self.embeddings = {}
        
        # Simple heuristic: min(50, vocab_size // 2)
        categorical_features = ["gender", "region", "pref_cat", "subscription", "device"]
        
        for feature in categorical_features:
            vocab = vocabularies[feature]
            self.string_lookups[feature] = tf.keras.layers.StringLookup(
                vocabulary=vocab, mask_token=None
            )
            self.embeddings[feature] = tf.keras.layers.Embedding(
                input_dim=len(vocab) + 1, # +1 for OOV
                output_dim=16
            )

        # 3. Dense Tower
        self.dense_tower = tf.keras.Sequential([
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.Dense(128)
        ])

    def adapt_numerical_features(self, df):
        """Helper to adapt normalization layers on training data"""
        self.age_normalization.adapt(df["age"].values)
        self.visits_normalization.adapt(df["visits"].values)

    def call(self, inputs):
        # A. Process Numerical
        age_feat = tf.reshape(self.age_normalization(inputs["age"]), (-1, 1))
        visits_feat = tf.reshape(self.visits_normalization(inputs["visits"]), (-1, 1))
        
        # B. Process Categorical
        cat_embeddings = []
        for feature, lookup in self.string_lookups.items():
            idx = lookup(inputs[feature])
            emb = self.embeddings[feature](idx)
            cat_embeddings.append(emb)
            
        # C. Raw History Embedding
        raw_embedding = inputs["user_embedding"]
        
        # D. Concatenate All
        concat_inputs = tf.concat([age_feat, visits_feat] + cat_embeddings + [raw_embedding], axis=1)
        
        # E. Dense Tower
        return self.dense_tower(concat_inputs)
