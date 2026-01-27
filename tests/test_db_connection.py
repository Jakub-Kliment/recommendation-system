import pytest
from unittest.mock import MagicMock, patch
import sys
import os
import psycopg2

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_pipeline.db_connection import init_db_pool, get_db_connection, get_db_cursor, query

@patch("data_pipeline.db_connection.psycopg2.pool.ThreadedConnectionPool")
def test_init_db_pool_success(mock_pool):
    # Reset global _pool for test
    import data_pipeline.db_connection
    data_pipeline.db_connection._pool = None
    
    init_db_pool()
    mock_pool.assert_called_once()
    assert data_pipeline.db_connection._pool is not None

@patch("data_pipeline.db_connection.psycopg2.pool.ThreadedConnectionPool")
def test_init_db_pool_failure(mock_pool):
    import data_pipeline.db_connection
    data_pipeline.db_connection._pool = None
    
    mock_pool.side_effect = Exception("Connection Failed")
    
    with pytest.raises(Exception):
        init_db_pool()

@patch("data_pipeline.db_connection._pool")
def test_get_db_connection(mock_pool):
    mock_conn = MagicMock()
    mock_pool.getconn.return_value = mock_conn
    
    with get_db_connection() as conn:
        assert conn == mock_conn
    
    mock_pool.putconn.assert_called_with(mock_conn)

@patch("data_pipeline.db_connection.get_db_connection")
def test_get_db_cursor_commit(mock_get_conn):
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.cursor.return_value = mock_cursor
    mock_get_conn.return_value.__enter__.return_value = mock_conn
    
    with get_db_cursor(commit=True) as cursor:
        cursor.execute("SELECT 1")
    
    mock_conn.commit.assert_called_once()
    mock_cursor.close.assert_called_once()

@patch("data_pipeline.db_connection.get_db_connection")
def test_get_db_cursor_rollback(mock_get_conn):
    mock_conn = MagicMock()
    mock_get_conn.return_value.__enter__.return_value = mock_conn
    
    with pytest.raises(RuntimeError):
        with get_db_cursor(commit=True) as cursor:
            raise RuntimeError("DB Error")
            
    mock_conn.rollback.assert_called_once()

@patch("data_pipeline.db_connection.pd.read_sql")
@patch("data_pipeline.db_connection.create_engine")
def test_query(mock_create_engine, mock_read_sql):
    import data_pipeline.db_connection
    data_pipeline.db_connection._engine = None
    
    mock_read_sql.return_value = "DataFrame"
    
    result = query("SELECT * FROM users")
    
    assert result == "DataFrame"
    mock_create_engine.assert_called()
