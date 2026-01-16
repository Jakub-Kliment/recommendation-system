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
    user_id INTEGER PRIMARY KEY NOT NULL,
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
    item_id SERIAL PRIMARY KEY,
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
    item_id INTEGER REFERENCES Items(item_id) ON DELETE CASCADE,
    tag_id INTEGER REFERENCES Tags(tag_id) ON DELETE CASCADE,
    PRIMARY KEY (item_id, tag_id)
);

CREATE TABLE IF NOT EXISTS Interactions (
    interaction_id SERIAL PRIMARY KEY,
    user_id INTEGER REFERENCES Users(user_id) ON DELETE CASCADE,
    item_id INTEGER REFERENCES Items(item_id) ON DELETE CASCADE,
    interaction_type INTERACTION,
    action_time TIMESTAMP DEFAULT NOW(),
    duration INTERVAL,
    event_data JSONB,
    interaction_embedding vector(384)
);

CREATE INDEX idx_users_embedding_ivfflat ON Users USING ivfflat (user_embedding vector_l2_ops) WITH (lists = 100);
CREATE INDEX idx_items_embedding_ivfflat ON Items USING ivfflat (item_embedding vector_l2_ops) WITH (lists = 100);
CREATE INDEX idx_interaction_embedding_ivfflat ON Interactions USING ivfflat (interaction_embedding vector_l2_ops) WITH (lists = 100);
CREATE INDEX idx_tags_embedding_ivfflat ON Tags USING ivfflat (tag_embedding vector_l2_ops) WITH (lists = 100);
CREATE INDEX idx_item_tags_embedding_ivfflat ON Items USING ivfflat (item_tags_embedding vector_l2_ops) WITH (lists = 100);
CREATE INDEX idx_interactions_action_time ON Interactions(action_time DESC); 
CREATE INDEX idx_interactions_users_items ON Interactions(user_id, item_id);
CREATE INDEX idx_tag_name ON Tags(tag_name);

-- ANALYZE Users; for ivfflat to analyse embeddings
-- ANALYZE Items; for ivfflat to analyse embeddings
