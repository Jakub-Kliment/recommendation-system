from data_pipeline.db_connection import get_db_cursor

class ModelRegistryService:
    def get_active_version(self, model_type: str, stage: str) -> str:
        """
        Resolves a model type and stage (e.g., 'user_tower', 'stable') 
        to a concrete TFS version label (e.g., '1').
        """
        with get_db_cursor() as cursor:
            cursor.execute("""
                SELECT r.version_label
                FROM ModelDeployments d
                JOIN ModelRegistry r ON d.version_id = r.version_id
                WHERE d.model_type = %s AND d.stage = %s
            """, (model_type, stage))
            result = cursor.fetchone()
            
            if result:
                return result[0]
            
            # Fallback defaults if registry is empty or missing
            return "1"

    def promote_model(self, model_type: str, version_label: str, target_stage: str):
        """
        Promotes a specific version to a target stage (e.g., 'canary' -> 'stable').
        Used for Automated Rollbacks.
        """
        with get_db_cursor(commit=True) as cursor:
            # Find version_id
            cursor.execute("SELECT version_id FROM ModelRegistry WHERE model_type = %s AND version_label = %s", (model_type, version_label))
            row = cursor.fetchone()
            if not row:
                raise ValueError(f"Model {model_type}:{version_label} not found")
            version_id = row[0]
            
            # Update deployment
            cursor.execute("""
                INSERT INTO ModelDeployments (model_type, stage, version_id, updated_at)
                VALUES (%s, %s, %s, NOW())
                ON CONFLICT (model_type, stage) 
                DO UPDATE SET version_id = EXCLUDED.version_id, updated_at = NOW()
            """, (model_type, target_stage, version_id))
