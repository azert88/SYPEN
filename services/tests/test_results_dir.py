"""One results folder per package: in the repo it is results/services; in the image EMS_RESULTS_DIR puts it on the /data volume."""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _results_dir(**env) -> str:
    e = {k: v for k, v in os.environ.items() if k != "EMS_RESULTS_DIR"} | env
    return subprocess.run([sys.executable, "-c", "from energymind_services.settings import RESULTS_DIR; print(RESULTS_DIR)"],
                          env=e, capture_output=True, text=True, check=True).stdout.strip()


def test_results_live_in_the_repo_results_folder_by_default():
    assert Path(_results_dir()) == REPO / "results" / "services"


def test_the_image_puts_results_on_the_data_volume():
    assert Path(_results_dir(EMS_RESULTS_DIR="/data/results")) == Path("/data/results")
    assert "EMS_RESULTS_DIR=/data/results" in (REPO / "services" / "Dockerfile").read_text(encoding="utf-8")
