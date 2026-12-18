"""The guidance change must leave models, XAI, thresholds and reliability gates untouched."""
import subprocess

import pytest

from component4_profiling_xai.experiments.parent_guidance_step10 import verify


def test_protected_files_and_gates_match_the_baseline_commit():
    try:
        verify.git("cat-file", "-e", f"{verify.BASELINE}^{{commit}}")
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("baseline commit is not available in this checkout")
    result = verify.verify()
    assert result["problems"] == []
    assert result["files_checked"] > 20
