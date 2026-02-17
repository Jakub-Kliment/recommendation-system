import logging
from data_pipeline.db_connection import get_db_cursor

logger = logging.getLogger("model_registry")

class ModelRegistryService:
    def get_active_version(self, model_type: str, stage: str) -> str:
        """
        Resolves a model type and stage to a concrete TFS version label.
        If stage is missing, falls back to the latest 'ready' model for that type.
        """
        with get_db_cursor() as cursor:
            # 1. Try explicit deployment stage
            cursor.execute("""
                SELECT r.version_label
                FROM ModelDeployments d
                JOIN ModelRegistry r ON d.version_id = r.version_id
                WHERE d.model_type = %s AND d.stage = %s
            """, (model_type, stage))
            result = cursor.fetchone()
            
            if result:
                return result[0]
            
            # 2. Fallback: Find the latest model marked as 'ready' (Golden Model discovery)
            cursor.execute("""
                SELECT version_label FROM ModelRegistry 
                WHERE model_type = %s AND status = 'ready'
                ORDER BY created_at DESC LIMIT 1
            """, (model_type,))
            fallback = cursor.fetchone()
            
            if fallback:
                logger.warning(f"Stage '{stage}' for '{model_type}' not found. Falling back to latest ready: {fallback[0]}")
                return fallback[0]
            
            # 3. Hard default for bootstrap
            logger.error(f"No models found for '{model_type}'. Using version '1' (Bootstrap).")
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
