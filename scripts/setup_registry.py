import os
import sys
import psycopg2
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_pipeline.db_connection import get_db_cursor

load_dotenv()

def setup_registry_tables():
    with get_db_cursor(commit=True) as cursor:
        print("Creating ModelRegistry table...")
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ModelRegistry (
                version_id SERIAL PRIMARY KEY,
                model_type VARCHAR(50) NOT NULL, -- 'user_tower', 'ranking_model'
                version_label VARCHAR(50) NOT NULL, -- e.g., '1', '2' (TFS version)
                fs_path VARCHAR(255),
                created_at TIMESTAMP DEFAULT NOW(),
                metrics JSONB,
                status VARCHAR(20) DEFAULT 'ready' -- 'training', 'ready', 'archived'
            );
        """)
        
        print("Creating ModelDeployments table...")
        # Maps a deployment stage ('stable', 'canary') to a specific version_id
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ModelDeployments (
                deployment_id SERIAL PRIMARY KEY,
                model_type VARCHAR(50) NOT NULL,
                stage VARCHAR(20) NOT NULL, -- 'stable', 'canary', 'shadow'
                version_id INTEGER REFERENCES ModelRegistry(version_id),
                updated_at TIMESTAMP DEFAULT NOW(),
                UNIQUE(model_type, stage)
            );
        """)
        
        # Seed initial data if empty
        cursor.execute("SELECT COUNT(*) FROM ModelRegistry")
        if cursor.fetchone()[0] == 0:
            print("Seeding initial registry data...")
            # Mock versions corresponding to what TFS might have loaded
            cursor.execute("""
                INSERT INTO ModelRegistry (model_type, version_label, status)
                VALUES 
                ('user_tower', '1', 'ready'),
                ('ranking_model', '1', 'ready'),
                ('user_tower', '2', 'ready'),
                ('ranking_model', '2', 'ready');
            """)
            
            # Map stable -> v1, canary -> v2
            cursor.execute("""
                INSERT INTO ModelDeployments (model_type, stage, version_id)
                VALUES
                ('user_tower', 'stable', 1),
                ('user_tower', 'canary', 2),
                ('ranking_model', 'stable', 2),
                ('ranking_model', 'canary', 4) -- ranking model v2
                ON CONFLICT (model_type, stage) DO NOTHING;
            """)

if __name__ == "__main__":
    setup_registry_tables()
    print("Model Registry setup complete.")
