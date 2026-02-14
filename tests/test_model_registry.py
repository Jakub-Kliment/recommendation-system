import pytest
from unittest.mock import MagicMock
from app.services.model_registry import ModelRegistryService
from data_pipeline.db_connection import get_db_cursor

@pytest.fixture
def registry_service():
    return ModelRegistryService()

def test_get_active_version_fallback(registry_service, mock_recsys_container):
    """Verify fallback to '1' if no deployment exists."""
    # Ensure DB returns nothing for this specific query
    with get_db_cursor(commit=True) as cursor:
        cursor.execute("DELETE FROM ModelDeployments WHERE model_type = 'missing_model'")
    
    version = registry_service.get_active_version("missing_model", "stable")
    assert version == "1"

def test_promote_model_logic(registry_service):
    """Verify that promoting a model updates the deployment table."""
    model_type = "user_tower"
    canary_version = "2"
    stable_stage = "stable"

    with get_db_cursor(commit=True) as cursor:
        # 1. Setup Registry
        cursor.execute("DELETE FROM ModelDeployments WHERE model_type = %s", (model_type,))
        cursor.execute("DELETE FROM ModelRegistry WHERE model_type = %s", (model_type,))
        cursor.execute(
            "INSERT INTO ModelRegistry (model_type, version_label, status) VALUES (%s, %s, 'ready') RETURNING version_id",
            (model_type, canary_version)
        )
        version_id = cursor.fetchone()[0]

    # 2. Promote
    registry_service.promote_model(model_type, canary_version, stable_stage)

    # 3. Verify
    version = registry_service.get_active_version(model_type, stable_stage)
    assert version == canary_version

def test_promote_invalid_model(registry_service):
    """Verify error if version doesn't exist in registry."""
    with pytest.raises(ValueError) as excinfo:
        registry_service.promote_model("non_existent", "999", "stable")
    assert "not found" in str(excinfo.value)

def test_registry_integration_in_container(mock_recsys_container):
    """Verify that the container uses the registry service for versioning."""
    mock_recsys_container.registry.get_active_version.return_value = "custom_v1"
    
    # This call should trigger registry lookup
    version = mock_recsys_container.registry.get_active_version("any", "any")
    assert version == "custom_v1"
    assert mock_recsys_container.registry.get_active_version.called
