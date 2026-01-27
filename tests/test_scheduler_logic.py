import pytest
from unittest.mock import patch, MagicMock
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.scheduler import run_training, run_indexing

@patch("scripts.scheduler.subprocess.run")
@patch("scripts.scheduler.logger")
def test_run_training_error(mock_logger, mock_subprocess):
    mock_subprocess.return_value.returncode = 1
    mock_subprocess.return_value.stderr = "Training Failed"
    
    run_training()
    
    mock_logger.error.assert_any_call("Training failed.")
    mock_logger.error.assert_any_call("Training Failed")

@patch("scripts.scheduler.subprocess.run")
@patch("scripts.scheduler.logger")
def test_run_training_exception(mock_logger, mock_subprocess):
    mock_subprocess.side_effect = Exception("Process Error")
    
    run_training()
    
    mock_logger.error.assert_called_with("Error executing training job: Process Error")

@patch("scripts.scheduler.subprocess.run")
@patch("scripts.scheduler.logger")
def test_run_indexing_error(mock_logger, mock_subprocess):
    mock_subprocess.return_value.returncode = 1
    mock_subprocess.return_value.stderr = "Indexing Failed"
    
    run_indexing()
    
    mock_logger.error.assert_any_call("Indexing failed.")

@patch("scripts.scheduler.subprocess.run")
@patch("scripts.scheduler.logger")
def test_run_indexing_exception(mock_logger, mock_subprocess):
    mock_subprocess.side_effect = Exception("Process Error")
    
    run_indexing()
    
    mock_logger.error.assert_called_with("Error executing indexing job: Process Error")
