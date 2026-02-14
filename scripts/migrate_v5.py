import os
import sys
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_pipeline.db_connection import get_db_cursor

load_dotenv()

def migrate():
    with get_db_cursor(commit=True) as cursor:
        print("Checking Interactions for experiment_group...")
        cursor.execute("SELECT column_name FROM information_schema.columns WHERE table_name = 'interactions' AND column_name = 'experiment_group'")
        if not cursor.fetchone():
            print("Adding experiment_group to Interactions...")
            cursor.execute("ALTER TABLE Interactions ADD COLUMN experiment_group VARCHAR(20) DEFAULT 'control'")
        
        print("Creating Impressions table...")
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS Impressions (
                impression_id SERIAL PRIMARY KEY,
                user_id VARCHAR(255) REFERENCES Users(user_id) ON DELETE CASCADE,
                item_ids VARCHAR(255)[] NOT NULL,
                action_time TIMESTAMP DEFAULT NOW(),
                experiment_group VARCHAR(20) DEFAULT 'control'
            );
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_impressions_action_time ON Impressions(action_time DESC)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_impressions_experiment_group ON Impressions(experiment_group)")

if __name__ == "__main__":
    migrate()
    print("Migration complete.")
