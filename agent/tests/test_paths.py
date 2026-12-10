"""Where results live: the repo's results/ in a checkout, and something sane in the image, where the package sits at
/app/energymind_agent (only four parents: `parents[4]` raised IndexError there) or in site-packages."""
from pathlib import Path

from energymind_agent.infra import paths
from energymind_agent.infra.paths import find_repo_root

REPO = Path(__file__).resolve().parents[2]


def test_checkout_root_is_the_repo():
    assert paths.REPO_ROOT == REPO
    assert paths.RESULTS_DIR == REPO / "results" / "agent"
    assert paths.SERVICES_RESULTS_DIR == REPO / "results" / "services"


def test_image_depth_does_not_raise_and_uses_the_data_dir():
    here = Path("/app/energymind_agent/infra/paths.py")
    assert find_repo_root(here, "/data") == Path("/data")
    assert find_repo_root(here, None) == Path("/app")


def test_degenerate_shallow_paths_do_not_raise():
    assert find_repo_root(Path("/paths.py"), "/data") == Path("/data")
    assert find_repo_root(Path("/infra/paths.py"), None) == Path("/")
    assert find_repo_root(Path("/agent/energymind_agent/infra/paths.py"), None) == Path("/agent")


def test_site_packages_install_is_not_taken_for_a_checkout():
    here = Path("/usr/local/lib/python3.14/site-packages/energymind_agent/infra/paths.py")
    assert find_repo_root(here, "/data") == Path("/data")
    assert find_repo_root(here, None) == Path("/usr/local/lib/python3.14/site-packages")
