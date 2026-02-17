import pytest
from unittest.mock import patch, MagicMock
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.scheduler import run_training, run_indexing

@patch("scripts.scheduler.subprocess.run")
@patch("scripts.scheduler.logger")
@patch("scripts.scheduler.time.sleep") # Don't actually sleep in tests
def test_run_training_error(mock_sleep, mock_logger, mock_subprocess):
    mock_subprocess.return_value.returncode = 1
    mock_subprocess.return_value.stderr = "Training Failed"
    
    run_training()
    
    # Check for retry log
    mock_logger.error.assert_any_call("Attempt 1 for train.py failed: Training Failed")
    mock_logger.critical.assert_called_with("Job train.py failed after 3 attempts.")

@patch("scripts.scheduler.subprocess.run")
@patch("scripts.scheduler.logger")
@patch("scripts.scheduler.time.sleep")
def test_run_training_exception(mock_sleep, mock_logger, mock_subprocess):
    mock_subprocess.side_effect = Exception("Process Error")
    
    run_training()
    
    mock_logger.error.assert_any_call("Exception during train.py (Attempt 1): Process Error")

@patch("scripts.scheduler.subprocess.run")
@patch("scripts.scheduler.logger")
@patch("scripts.scheduler.time.sleep")
def test_run_indexing_error(mock_sleep, mock_logger, mock_subprocess):
    mock_subprocess.return_value.returncode = 1
    mock_subprocess.return_value.stderr = "Indexing Failed"
    
    run_indexing()
    
    mock_logger.error.assert_any_call("Attempt 1 for index_items.py failed: Indexing Failed")

@patch("scripts.scheduler.subprocess.run")
@patch("scripts.scheduler.logger")
@patch("scripts.scheduler.time.sleep")
def test_run_indexing_exception(mock_sleep, mock_logger, mock_subprocess):
    mock_subprocess.side_effect = Exception("Process Error")
    
    run_indexing()
    
    mock_logger.error.assert_any_call("Exception during index_items.py (Attempt 1): Process Error")
