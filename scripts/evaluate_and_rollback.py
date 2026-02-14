import os
import sys
import logging
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_pipeline.db_connection import get_db_cursor
from app.services.model_registry import ModelRegistryService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("auto_rollback")

load_dotenv()

def calculate_ctr(group: str, window_minutes: int = 60):
    with get_db_cursor() as cursor:
        # Get Impressions
        cursor.execute("""
            SELECT COUNT(*) FROM Impressions 
            WHERE experiment_group = %s 
            AND action_time > NOW() - interval '%s minutes'
        """, (group, window_minutes))
        impressions = cursor.fetchone()[0]
        
        if impressions == 0:
            return 0.0
            
        # Get Clicks
        cursor.execute("""
            SELECT COUNT(*) FROM Interactions 
            WHERE experiment_group = %s 
            AND interaction_type = 'click'
            AND action_time > NOW() - interval '%s minutes'
        """, (group, window_minutes))
        clicks = cursor.fetchone()[0]
        
        return clicks / impressions

def evaluate_and_rollback():
    registry = ModelRegistryService()
    
    # We compare 'treatment' (canary) vs 'control' (stable)
    # Note: In our recommend logic, group 'treatment' maps to 'canary' stage
    # and 'control' maps to 'stable' stage.
    
    logger.info("Evaluating Canary performance...")
    control_ctr = calculate_ctr("control")
    treatment_ctr = calculate_ctr("treatment")
    
    logger.info(f"Control CTR: {control_ctr:.4f}")
    logger.info(f"Treatment (Canary) CTR: {treatment_ctr:.4f}")
    
    if treatment_ctr == 0 and control_ctr == 0:
        logger.info("Insufficient data for evaluation.")
        return

    # Rollback if treatment is > 20% worse than control
    THRESHOLD = 0.8 
    if treatment_ctr < (control_ctr * THRESHOLD):
        logger.warning("Canary model underperforming! Triggering rollback...")
        
        # 1. Get the current stable version
        stable_version = registry.get_active_version("user_tower", "stable")
        
        # 2. Revert canary stage to stable version (The Rollback)
        registry.promote_model("user_tower", stable_version, "canary")
        
        # Do same for ranking if needed
        stable_ranker = registry.get_active_version("ranking_model", "stable")
        registry.promote_model("ranking_model", stable_ranker, "canary")
        
        logger.info(f"Rollback complete. Canary stage now points to stable versions.")
    else:
        logger.info("Canary model performance is within acceptable bounds.")

if __name__ == "__main__":
    evaluate_and_rollback()
