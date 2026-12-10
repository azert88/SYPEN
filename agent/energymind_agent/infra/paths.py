"""Where measured results live: one folder per package under the repo's `results/` (never hard-code these elsewhere)."""
import os
from pathlib import Path


def find_repo_root(here: Path, data_dir: str | None = None) -> Path:
    """The checkout root when this file sits at <root>/agent/energymind_agent/infra/; anywhere else (the image's
    /app/energymind_agent copy, or a site-packages install) the data dir (EM_DATA_DIR), else the folder that holds the
    package. Never indexes past the path's own parents: the /app copy has only four, where `parents[4]` raised."""
    parts = here.parts[-4:-3]             # <root>/agent/energymind_agent/infra/paths.py: the folder above the package
    if parts == ("agent",) and here.parents[2].parent != here.parents[2] and (here.parents[3] / "contracts").is_dir():
        return here.parents[3]
    return Path(data_dir) if data_dir else here.parent.parent.parent


REPO_ROOT = find_repo_root(Path(__file__).resolve(), os.environ.get("EM_DATA_DIR"))
RESULTS_DIR = REPO_ROOT / "results" / "agent"                  # the agent's own studies (watch_study.json, agent_eval*.json)
SERVICES_RESULTS_DIR = REPO_ROOT / "results" / "services"    # the services' studies, which the agent only reads
