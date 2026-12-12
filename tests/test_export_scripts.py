import os
import subprocess
import sys

import pytest

from test_config import ROOT


@pytest.mark.skipif(sys.platform != "win32", reason="checks the Windows guard")
@pytest.mark.parametrize("script", ["export_coreml.py", "verify_coreml.py"])
def test_windows_guard(script):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--help-not-needed"],
                       capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONUTF8": "1"})
    assert r.returncode == 2
    assert "macOS" in (r.stdout + r.stderr)
