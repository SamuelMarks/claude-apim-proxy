"""
Test module.
"""

from fastapi.testclient import TestClient
import httpx
import respx

from claude_proxy.main import app
from claude_proxy.config import API_URL

client = TestClient(app)


def test_list_models_hardcoded() -> None:
    """
    Test test_list_models_hardcoded.
    """
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert "data" in data
    # Ensure some hardcoded models are present
    model_ids = [m["id"] for m in data["data"]]
    assert "claude-3-7-sonnet-20250219" in model_ids


@respx.mock
def test_list_models_dynamic_discovery_success() -> None:
    """
    Test test_list_models_dynamic_discovery_success.
    """
    # Clear the cache for the test
    import claude_proxy.routes.models as models_module

    models_module.discovered_models_cache.clear()

    mock_response = {
        "data": [
            {"id": "dynamic-model-1", "display_name": "Dynamic Model"},
            {"id": "claude-3-7-sonnet-20250219"},  # Already in hardcoded
        ]
    }
    respx.get(API_URL).mock(return_value=httpx.Response(200, json=mock_response))

    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()

    model_ids = [m["id"] for m in data["data"]]
    assert "dynamic-model-1" in model_ids
    assert "claude-3-7-sonnet-20250219" in model_ids

    # Check cache and MODEL_MAPPING updates
    assert "dynamic-model-1" in models_module.discovered_models_cache

    from claude_proxy.config import MODEL_MAPPING

    assert "dynamic-model-1" in MODEL_MAPPING
    assert MODEL_MAPPING["dynamic-model-1"] == "dynamic-model-1"


@respx.mock
def test_list_models_dynamic_discovery_bad_format() -> None:
    """
    Test test_list_models_dynamic_discovery_bad_format.
    """
    respx.get(API_URL).mock(return_value=httpx.Response(200, json={"not_data": []}))
    response = client.get("/v1/models")
    assert response.status_code == 200


@respx.mock
def test_list_models_dynamic_discovery_http_error() -> None:
    """
    Test test_list_models_dynamic_discovery_http_error.
    """
    respx.get(API_URL).mock(return_value=httpx.Response(500, text="Error"))
    response = client.get("/v1/models")
    assert response.status_code == 200


@respx.mock
def test_list_models_dynamic_discovery_exception() -> None:
    """
    Test test_list_models_dynamic_discovery_exception.
    """
    respx.get(API_URL).mock(side_effect=Exception("Network failure"))
    response = client.get("/v1/models")
    assert response.status_code == 200


@respx.mock
def test_list_models_dynamic_discovery_branch_edges() -> None:
    """
    Test test_list_models_dynamic_discovery_branch_edges.
    """
    import claude_proxy.routes.models as models_module

    models_module.discovered_models_cache.clear()

    mock_response = {
        "data": [
            "not_a_dict",  # Triggers 55->54 (model is not dict)
            {"not_id": "val"},  # Triggers 55->54 (no id in dict)
        ]
    }
    respx.get(API_URL).mock(return_value=httpx.Response(200, json=mock_response))
    response = client.get("/v1/models")
    assert response.status_code == 200

    # Trigger 69->54: new model but already in MODEL_MAPPING somehow?
    # Actually, if m_id is already in available_models, it skips to 54.
    # But line 69 is `if m_id not in MODEL_MAPPING:`.
    # Wait, `available_models` is seeded from `MODEL_MAPPING`.
    # So if `m_id` is NOT in `available_models`, it CANNOT be in `MODEL_MAPPING`.
    # Therefore `m_id not in MODEL_MAPPING` is ALWAYS True if we reach line 69!
    # This means the `if` at line 69 can never be false. We should remove the `if` or just accept it's unreachable.
