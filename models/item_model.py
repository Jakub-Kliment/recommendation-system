import tensorflow as tf
import numpy as np

class ItemModel(tf.keras.Model):
    """
    Rich Item Tower that learns from:
    1. Categorical features (Category, Language)
    2. Numerical features (Publish Date - Temporal)
    3. Pre-computed content embedding (Title/Description vector)
    4. Advanced Architecture: ResNet-like Dense Tower
    """

    def __init__(self, vocabularies):
        super().__init__()
        
        self.string_lookups = {}
        self.embeddings = {}
        
        # 1. Categorical
        categorical_features = ["category", "lang"]
        for feature in categorical_features:
            vocab = vocabularies[feature]
            self.string_lookups[feature] = tf.keras.layers.StringLookup(
                vocabulary=vocab, mask_token=None
            )
            self.embeddings[feature] = tf.keras.layers.Embedding(
                input_dim=len(vocab) + 1,
                output_dim=32 # Increased dimension
            )

        # 2. Numerical (Temporal) - Logarithmic Freshness
        # We transform publish_date into 'age' in seconds, then log-scale it.
        # This normalization layer will handle the log-transformed values.
        self.freshness_normalization = tf.keras.layers.Normalization(axis=None)

        # 3. Dense Tower (ResNet-like)
        # Projection layer to get to hidden dimension
        self.projection = tf.keras.layers.Dense(256, activation="relu")
        
        # Residual Blocks
        self.res_blocks = []
        for _ in range(2): # Depth of 2 blocks
            self.res_blocks.append(tf.keras.Sequential([
                tf.keras.layers.Dense(256, activation="relu"),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.Dropout(0.1),
                tf.keras.layers.Dense(256) # Linear output for addition
            ]))

        # Final compression
        self.final_layer = tf.keras.layers.Dense(128)

    def adapt_numerical_features(self, df):
        """Helper to adapt normalization layers on training data"""
        if "publish_date" in df:
            self.publish_date_normalization.adapt(df["publish_date"].values)

    def set_stats(self, stats):
        """Set normalization statistics from metadata"""
        if "freshness" in stats:
            self.freshness_normalization.build((None,))
            self.freshness_normalization.set_weights([
                np.array(stats["freshness"]["mean"], dtype=np.float32),
                np.array(stats["freshness"]["variance"], dtype=np.float32),
                np.array(1, dtype=np.int64) # count
            ])

    def call(self, inputs):
        # A. Categorical
        cat_embeddings = []
        for feature, lookup in self.string_lookups.items():
            idx = lookup(inputs[feature])
            emb = self.embeddings[feature](idx)
            cat_embeddings.append(emb)
            
        # B. Numerical (Temporal) - Logarithmic Freshness
        # current_time is passed in features during training/inference
        # age = max(0, current_time - publish_date)
        # freshness = log(1 + age / 3600)  # scale by hour
        pub_date = tf.cast(inputs["publish_date"], tf.float32)
        curr_time = tf.cast(inputs.get("action_time", tf.timestamp()), tf.float32)
        
        age_hours = (curr_time - pub_date) / 3600.0
        freshness = tf.math.log1p(tf.maximum(0.0, age_hours))
        freshness_feat = tf.reshape(self.freshness_normalization(freshness), (-1, 1))
            
        # C. Raw Content Embedding
        raw_embedding = inputs["item_embedding"]
        
        # D. Concatenate
        concat_inputs = tf.concat(cat_embeddings + [freshness_feat, raw_embedding], axis=1)
        
        # E. Dense Tower with Residuals
        x = self.projection(concat_inputs)
        
        for block in self.res_blocks:
            # Skip connection
            x = x + block(x)
            x = tf.nn.relu(x) # Activation after addition
            
        return self.final_layer(x)