import os
import subprocess
import logging
import time
from apscheduler.schedulers.blocking import BlockingScheduler
from datetime import datetime

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("scheduler")

def run_job_with_retries(script_name, retries=3):
    logger.info(f"Starting scheduled job: {script_name}")
    script_path = os.path.join(os.path.dirname(__file__), script_name)
    
    for i in range(retries):
        try:
            result = subprocess.run(['python3', script_path], capture_output=True, text=True)
            if result.returncode == 0:
                logger.info(f"Job {script_name} completed successfully on attempt {i+1}.")
                return True
            else:
                logger.error(f"Attempt {i+1} for {script_name} failed: {result.stderr}")
        except Exception as e:
            logger.error(f"Exception during {script_name} (Attempt {i+1}): {e}")
        
        if i < retries - 1:
            logger.info(f"Retrying {script_name} in 60 seconds...")
            import time
            time.sleep(60)
            
    logger.critical(f"Job {script_name} failed after {retries} attempts.")
    return False

def run_training():
    run_job_with_retries('train.py')

def run_indexing():
    run_job_with_retries('index_items.py')

if __name__ == "__main__":
    scheduler = BlockingScheduler()
    
    scheduler.add_job(run_training, 'cron', hour=2, minute=0)
    scheduler.add_job(run_indexing, 'cron', hour=2, minute=30)
    
    logger.info("Scheduler started. Jobs scheduled: Training (02:00), Indexing (02:30).")
    
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        pass
