import pytest
from unittest.mock import patch, MagicMock
from scripts.evaluate_and_rollback import calculate_ctr, evaluate_and_rollback
from data_pipeline.db_connection import get_db_cursor

def test_calculate_ctr_logic(db_connection):
    # 1. Seed some impressions and clicks
    with get_db_cursor(commit=True) as cursor:
        cursor.execute("DELETE FROM Impressions; DELETE FROM Interactions; DELETE FROM Items WHERE item_id = 'i'; DELETE FROM Users WHERE user_id = 'u';")
        cursor.execute("INSERT INTO Users (user_id) VALUES ('u')")
        cursor.execute("INSERT INTO Items (item_id, title, category) VALUES ('i', 'T', 'C')")
        
        # 100 impressions for control
        for _ in range(100):
            cursor.execute("INSERT INTO Impressions (user_id, item_ids, experiment_group) VALUES ('u', ARRAY['i'], 'control')")
        
        # 10 clicks for control (10% CTR)
        for _ in range(10):
            cursor.execute("INSERT INTO Interactions (user_id, item_id, interaction_type, experiment_group) VALUES ('u', 'i', 'click', 'control')")

    ctr = calculate_ctr("control")
    assert ctr == 0.1

def test_rollback_trigger(mock_recsys_container):
    """Verify rollback is called when treatment CTR is low."""
    with patch("scripts.evaluate_and_rollback.calculate_ctr") as mock_ctr:
        # Control 10%, Treatment 2% (Way below threshold)
        mock_ctr.side_effect = [0.1, 0.02]
        
        with patch("scripts.evaluate_and_rollback.ModelRegistryService") as mock_registry_class:
            mock_registry = mock_registry_class.return_value
            mock_registry.get_active_version.return_value = "v_golden"
            
            evaluate_and_rollback()
            
            # Should have promoted v_golden to canary (The rollback)
            mock_registry.promote_model.assert_any_call("user_tower", "v_golden", "canary")
            mock_registry.promote_model.assert_any_call("ranking_model", "v_golden", "canary")

def test_no_rollback_if_performing_well():
    with patch("scripts.evaluate_and_rollback.calculate_ctr") as mock_ctr:
        # Control 10%, Treatment 9% (Within threshold)
        mock_ctr.side_effect = [0.1, 0.09]
        
        with patch("scripts.evaluate_and_rollback.ModelRegistryService") as mock_registry_class:
            mock_registry = mock_registry_class.return_value
            evaluate_and_rollback()
            assert not mock_registry.promote_model.called
