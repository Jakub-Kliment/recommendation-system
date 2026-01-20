CREATE EXTENSION IF NOT EXISTS vector;

-- Seed for Tags
INSERT INTO Tags (tag_name) VALUES
('AI'),
('Technology'),
('Health'),
('Sports'),
('Finance')
ON CONFLICT DO NOTHING;

-- Seed for Users
INSERT INTO Users (user_id, age, gender, region, visits, pref_cat, subscription, device, user_embedding)
VALUES
('1', 25, 'male', 'US', 12, 'Technology', 'free', 'pc', (SELECT array_agg(0.1)::vector(384) FROM generate_series(1, 384))),
('2', 30, 'female', 'UK', 8, 'Health', 'premium', 'phone', (SELECT array_agg(0.2)::vector(384) FROM generate_series(1, 384))),
('3', 28, 'other', 'CA', 5, 'Sports', 'article', 'laptop', (SELECT array_agg(0.3)::vector(384) FROM generate_series(1, 384))),
('4', 35, 'unknown', 'DE', 7, 'Finance', 'author', 'tablet', (SELECT array_agg(0.4)::vector(384) FROM generate_series(1, 384))),
('5', 22, 'female', 'FR', 10, 'AI', 'free', 'pc', (SELECT array_agg(0.5)::vector(384) FROM generate_series(1, 384)))
ON CONFLICT DO NOTHING;

-- Seed for Items
INSERT INTO Items (item_id, category, title, publish_date, lang, item_embedding, item_retrieval_embedding)
VALUES
('1', 'Technology', 'The Future of AI', NOW(), 'EN', (SELECT array_agg(0.1)::vector(384) FROM generate_series(1, 384)), (SELECT array_agg(0.1)::vector(128) FROM generate_series(1, 128))),
('2', 'Health', 'Top 10 Health Tips', NOW(), 'EN', (SELECT array_agg(0.2)::vector(384) FROM generate_series(1, 384)), (SELECT array_agg(0.2)::vector(128) FROM generate_series(1, 128))),
('3', 'Sports', 'Soccer World Cup Updates', NOW(), 'EN', (SELECT array_agg(0.3)::vector(384) FROM generate_series(1, 384)), (SELECT array_agg(0.3)::vector(128) FROM generate_series(1, 128))),
('4', 'Finance', 'Investing in 2025', NOW(), 'EN', (SELECT array_agg(0.4)::vector(384) FROM generate_series(1, 384)), (SELECT array_agg(0.4)::vector(128) FROM generate_series(1, 128))),
('5', 'AI', 'AI Breakthroughs 2025', NOW(), 'EN', (SELECT array_agg(0.5)::vector(384) FROM generate_series(1, 384)), (SELECT array_agg(0.5)::vector(128) FROM generate_series(1, 128)))
ON CONFLICT DO NOTHING;

-- Seed for ItemTags
INSERT INTO ItemTags (item_id, tag_id)
SELECT i.item_id, t.tag_id
FROM Items i
JOIN Tags t ON i.category = t.tag_name
ON CONFLICT DO NOTHING;

-- Seed for Interactions
INSERT INTO Interactions (user_id, item_id, interaction_type, duration, event_data)
VALUES
('1', '1', 'click', INTERVAL '5 minutes', '{"source": "email"}'),
('1', '2', 'read', INTERVAL '15 minutes', '{"source": "website"}'),
('2', '2', 'like', INTERVAL '1 minutes', '{"source": "mobile"}'),
('3', '3', 'share', INTERVAL '2 minutes', '{"source": "social"}'),
('4', '4', 'subscribe', INTERVAL '0 minutes', '{"source": "website"}'),
('5', '5', 'open', INTERVAL '3 minutes', '{"source": "email"}')
ON CONFLICT DO NOTHING;
