"""
Common pytest fixtures for the Claude Proxy tests.
"""

import os
import pytest
from typing import Generator


@pytest.fixture(autouse=True)
def setup_env() -> Generator[None, None, None]:
    """
    Sets up the environment variables needed for testing.

    Yields:
        None
    """
    os.environ["SECURE_GPT"] = "test-key"
    yield
