import tensorflow as tf
import numpy as np

class UserModel(tf.keras.Model):
    """
    Rich User Tower that learns from:
    1. Numerical features (Age, Visits)
    2. Categorical features (Gender, Region, etc.)
    3. Pre-computed content embedding (History vector)
    4. Advanced Architecture: ResNet-like Dense Tower
    """

    def __init__(self, vocabularies):
        super().__init__()
        
        # 1. Numerical Features
        self.age_normalization = tf.keras.layers.Normalization(axis=None)
        self.visits_normalization = tf.keras.layers.Normalization(axis=None)

        # 2. Categorical Features
        self.string_lookups = {}
        self.embeddings = {}
        
        categorical_features = ["gender", "region", "pref_cat", "subscription", "device"]
        
        for feature in categorical_features:
            vocab = vocabularies[feature]
            self.string_lookups[feature] = tf.keras.layers.StringLookup(
                vocabulary=vocab, mask_token=None
            )
            self.embeddings[feature] = tf.keras.layers.Embedding(
                input_dim=len(vocab) + 2, # +1 for OOV, +1 for potential masking
                output_dim=32 # Increased dimension
            )

        # 3. Sequential History (GRU)
        item_vocab = vocabularies["item_id"]
        self.history_lookup = tf.keras.layers.StringLookup(
            vocabulary=item_vocab, mask_token=""
        )
        self.history_embedding = tf.keras.layers.Embedding(
            input_dim=len(item_vocab) + 2, # +1 for OOV, +1 for mask
            output_dim=64
        )
        self.history_gru = tf.keras.layers.GRU(64)

        # 4. Dense Tower (ResNet-like)
        self.projection = tf.keras.layers.Dense(256, activation="relu")
        
        self.res_blocks = []
        for _ in range(2): 
            self.res_blocks.append(tf.keras.Sequential([
                tf.keras.layers.Dense(256, activation="relu"),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.Dropout(0.1),
                tf.keras.layers.Dense(256) 
            ]))

        self.final_layer = tf.keras.layers.Dense(128)

    def adapt_numerical_features(self, df):
        """Helper to adapt normalization layers on training data"""
        self.age_normalization.adapt(df["age"].values)
        self.visits_normalization.adapt(df["visits"].values)

    def set_stats(self, stats):
        """Set normalization statistics from metadata"""
        if "age" in stats:
            self.age_normalization.build((None,))
            self.age_normalization.set_weights([
                np.array(stats["age"]["mean"], dtype=np.float32),
                np.array(stats["age"]["variance"], dtype=np.float32),
                np.array(1, dtype=np.int64) # count
            ])
        if "visits" in stats:
            self.visits_normalization.build((None,))
            self.visits_normalization.set_weights([
                np.array(stats["visits"]["mean"], dtype=np.float32),
                np.array(stats["visits"]["variance"], dtype=np.float32),
                np.array(1, dtype=np.int64) # count
            ])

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
        
        # D. Sequential History
        history_ids = self.history_lookup(inputs["history"])
        history_embs = self.history_embedding(history_ids)
        history_feat = self.history_gru(history_embs)

        # E. Concatenate All
        concat_inputs = tf.concat([age_feat, visits_feat] + cat_embeddings + [raw_embedding, history_feat], axis=1)
        
        # F. Dense Tower with Residuals
        x = self.projection(concat_inputs)
        
        for block in self.res_blocks:
            x = x + block(x)
            x = tf.nn.relu(x)
            
        return self.final_layer(x)
