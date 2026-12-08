
import os
import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_config_import(env_overrides):
    """Import config in a separate process with test environment variables."""
    env = os.environ.copy()
    env.update(env_overrides)

    return subprocess.run(
        [sys.executable, "-c", "import src.utils.config"],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("setting", "value", "expected_error"),
    [
        (
            "APP_ENV",
            "invalid",
            "APP_ENV must be development, testing, or production.",
        ),
        (
            "LOG_LEVEL",
            "INVALID",
            "Invalid LOG_LEVEL: INVALID",
        ),
        (
            "LLM_PROVIDER",
            "unsupported",
            "Unsupported LLM_PROVIDER: unsupported. Currently supported providers: openai, gemini.",
        ),
        (
            "TOP_K",
            "abc",
            "TOP_K must be an integer.",
        ),
        (
            "CHUNK_SIZE",
            "0",
            "CHUNK_SIZE must be >= 1.",
        ),
        (
            "CHUNK_OVERLAP",
            "800",
            "CHUNK_OVERLAP must be smaller than CHUNK_SIZE.",
        ),
        (
            "TOP_K",
            "0",
            "TOP_K must be >= 1.",
        ),
                (
            "CHUNK_SIZE",
            "abc",
            "CHUNK_SIZE must be an integer.",
        ),
        (
            "CHUNK_OVERLAP",
            "-1",
            "CHUNK_OVERLAP must be >= 0.",
        ),
    ],
)
def test_invalid_configuration_is_rejected(
    setting, value, expected_error
):
    result = run_config_import({setting: value})

    assert result.returncode != 0
    assert expected_error in result.stderr
