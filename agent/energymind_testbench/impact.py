"""The impact study loader moved to the agent package (energymind_agent.service.evidence): the platform's Evidence view
uses it in production. Re-exported here for the test bench's /impact page."""
from energymind_agent.service.evidence import (DEFAULT, SHOWN_TRACE, last_version, load_case, load_impact,  # noqa: F401
                                               results_path)
