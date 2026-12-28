"""`python scripts/<name>.py` puts scripts/ on the import path, not the repository root."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'


@pytest.mark.parametrize(
    'name',
    [
        'index_manuals',
        'import_pf_circular_index',
        'verify_policy_pdfs',
        'add_missing_pages',
        'reread_poor_scans',
        'rebuild_vectors',
        'index_hindi_circulars',
        'replace_hindi_readings',
    ],
)
def test_script_finds_the_epfo_package_when_run_directly(name, tmp_path):
    env = {key: value for key, value in os.environ.items() if key != 'PYTHONPATH'}
    code = f'import sys; sys.path[0] = {str(SCRIPTS)!r}; import {name}'
    result = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
