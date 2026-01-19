import os
import subprocess
import logging
from apscheduler.schedulers.blocking import BlockingScheduler
from datetime import datetime

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("scheduler")

def run_training():
    logger.info("Starting scheduled training job...")
    try:
        # Run train.py as a subprocess
        script_path = os.path.join(os.path.dirname(__file__), 'train.py')
        result = subprocess.run(['python3', script_path], capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info("Training completed successfully.")
            logger.info(result.stdout)
        else:
            logger.error("Training failed.")
            logger.error(result.stderr)
            
    except Exception as e:
        logger.error(f"Error executing training job: {e}")

def run_indexing():
    logger.info("Starting scheduled indexing job...")
    try:
        # Run index_items.py as a subprocess
        script_path = os.path.join(os.path.dirname(__file__), 'index_items.py')
        result = subprocess.run(['python3', script_path], capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info("Indexing completed successfully.")
            logger.info(result.stdout)
        else:
            logger.error("Indexing failed.")
            logger.error(result.stderr)
            
    except Exception as e:
        logger.error(f"Error executing indexing job: {e}")

if __name__ == "__main__":
    scheduler = BlockingScheduler()
    
    # Schedule Training for 2:00 AM daily
    scheduler.add_job(run_training, 'cron', hour=2, minute=0)
    
    # Schedule Indexing for 2:30 AM daily
    scheduler.add_job(run_indexing, 'cron', hour=2, minute=30)
    
    logger.info("Scheduler started. Jobs scheduled: Training (02:00), Indexing (02:30).")
    
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        pass
