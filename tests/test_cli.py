import json
import subprocess
import sys


def test_doctor_runs():
    from blockwatch.cli import main

    assert main(["doctor"]) == 0


def test_generate_cli(tmp_path):
    from blockwatch.cli import main

    root = tmp_path / "ds"
    code = main(["generate", "--root", str(root), "--episodes", "3", "--seed", "1", "--no-render"])
    assert code == 0
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["n_episodes"] == 3
    assert manifest["provenance"]["kind"] == "generated"


def test_version_flag():
    out = subprocess.run(
        [sys.executable, "-m", "blockwatch", "--version"], capture_output=True, text=True
    )
    assert "0.1.0" in out.stdout + out.stderr
