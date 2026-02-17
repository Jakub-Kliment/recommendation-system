CREATE EXTENSION IF NOT EXISTS vector;

CREATE TYPE GENDER AS ENUM ('male', 'female', 'other', 'unknown');
CREATE TYPE SUBSCRIPTION AS ENUM ('free', 'article', 'author', 'premium');
CREATE TYPE DEVICE AS ENUM ('pc', 'laptop', 'phone', 'tablet', 'other', 'unknown');
CREATE TYPE INTERACTION AS ENUM (
    'click',
    'open',
    'read',
    'share',
    'like',
    'comment',
    'donate',
    'subscribe',
    'unsubscribe'
);

CREATE TABLE IF NOT EXISTS Users (
    user_id VARCHAR(255) PRIMARY KEY NOT NULL,
    age INTEGER,
    gender GENDER,
    region VARCHAR(30),
    visits INTEGER,
    pref_cat VARCHAR(30),
    subscription SUBSCRIPTION,
    created_at TIMESTAMP DEFAULT NOW(),
    last_visit TIMESTAMP DEFAULT NOW(),
    device DEVICE,
    user_embedding vector(384)
);

CREATE TABLE IF NOT EXISTS Tags (
    tag_id SERIAL PRIMARY KEY,
    tag_name TEXT UNIQUE,
    tag_embedding vector(384)
);


CREATE TABLE IF NOT EXISTS Items (
    item_id VARCHAR(255) PRIMARY KEY NOT NULL,
    category VARCHAR(30) NOT NULL,
    title VARCHAR(255) NOT NULL,
    publish_date TIMESTAMP DEFAULT NOW(),
    last_modification TIMESTAMP DEFAULT NOW(),
    lang VARCHAR(20),
    item_embedding vector(384),
    item_tags_embedding vector (384),
    item_retrieval_embedding vector(128)
);

CREATE TABLE IF NOT EXISTS ItemTags (
    item_id VARCHAR(255) REFERENCES Items(item_id) ON DELETE CASCADE,
    tag_id INTEGER REFERENCES Tags(tag_id) ON DELETE CASCADE,
    PRIMARY KEY (item_id, tag_id)
);

CREATE TABLE IF NOT EXISTS Interactions (
    interaction_id SERIAL PRIMARY KEY,
    user_id VARCHAR(255) REFERENCES Users(user_id) ON DELETE CASCADE,
    item_id VARCHAR(255) REFERENCES Items(item_id) ON DELETE CASCADE,
    interaction_type INTERACTION,
    action_time TIMESTAMP DEFAULT NOW(),
    duration INTERVAL,
    event_data JSONB,
    experiment_group VARCHAR(20) DEFAULT 'control',
    interaction_embedding vector(384)
);

CREATE TABLE IF NOT EXISTS Impressions (
    impression_id SERIAL PRIMARY KEY,
    user_id VARCHAR(255) REFERENCES Users(user_id) ON DELETE CASCADE,
    item_ids VARCHAR(255)[] NOT NULL, -- Array of items shown
    action_time TIMESTAMP DEFAULT NOW(),
    experiment_group VARCHAR(20) DEFAULT 'control'
);

CREATE INDEX idx_impressions_action_time ON Impressions(action_time DESC);
CREATE INDEX idx_impressions_experiment_group ON Impressions(experiment_group);

CREATE INDEX idx_users_embedding_hnsw ON Users USING hnsw (user_embedding vector_l2_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX idx_items_embedding_hnsw ON Items USING hnsw (item_embedding vector_l2_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX idx_interaction_embedding_hnsw ON Interactions USING hnsw (interaction_embedding vector_l2_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX idx_tags_embedding_hnsw ON Tags USING hnsw (tag_embedding vector_l2_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX idx_item_tags_embedding_hnsw ON Items USING hnsw (item_tags_embedding vector_l2_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX idx_items_retrieval_hnsw ON Items USING hnsw (item_retrieval_embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);

CREATE INDEX idx_interactions_action_time ON Interactions(action_time DESC); 
CREATE INDEX idx_interactions_users_items ON Interactions(user_id, item_id);
CREATE INDEX idx_tag_name ON Tags(tag_name);

-- Model Registry for Versioning & Rollbacks
CREATE TABLE IF NOT EXISTS ModelRegistry (
    version_id SERIAL PRIMARY KEY,
    model_type VARCHAR(50) NOT NULL, -- 'user_tower', 'ranking_model'
    version_label VARCHAR(50) NOT NULL, -- e.g., '1', '2' (TFS version)
    fs_path VARCHAR(255),
    created_at TIMESTAMP DEFAULT NOW(),
    metrics JSONB,
    status VARCHAR(20) DEFAULT 'ready' -- 'training', 'ready', 'archived'
);

-- Maps a deployment stage ('stable', 'canary') to a specific version_id
CREATE TABLE IF NOT EXISTS ModelDeployments (
    deployment_id SERIAL PRIMARY KEY,
    model_type VARCHAR(50) NOT NULL,
    stage VARCHAR(20) NOT NULL, -- 'stable', 'canary', 'shadow'
    version_id INTEGER REFERENCES ModelRegistry(version_id),
    updated_at TIMESTAMP DEFAULT NOW(),
    UNIQUE(model_type, stage)
);

