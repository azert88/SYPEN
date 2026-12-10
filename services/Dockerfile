# EnergyMind stand-in services (feeder/grid/checks, cases, approvals, scenario bench). One image, one module per
# container (see ../compose.yaml). The dataset and the learned artefacts live in the /data volume, prepared once by
#   docker compose run --rm feeder python -m energymind_services.setup
FROM python:3.14-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY contracts /src/contracts
RUN pip install --no-cache-dir /src/contracts
# the law engine (our package, physics): its pyproject and its package (with the packaged laws.yaml) only
COPY physics/pyproject.toml /src/physics/
COPY physics/energymind_physics /src/physics/energymind_physics
RUN pip install --no-cache-dir /src/physics
COPY services/pyproject.toml /app/
COPY services/energymind_services /app/energymind_services
COPY services/configs /app/configs
# the agent's policy file: the reference detector abstains with the policy's own thresholds
COPY agent/configs/policy.yaml /agent/configs/policy.yaml
RUN pip install --no-cache-dir /app numba
ENV EMS_DATA_ROOT=/data/raw/pes-test/output EMS_RESULTS_DIR=/data/results
# /data must belong to the service user: an empty named volume takes the ownership of the image's directory on first
# use (found on the first Docker run, 2026-11-11: setup failed with 'Permission denied: /app/data/raw')
RUN mkdir -p /data/results && chown -R 10001:10001 /data && ln -s /data /app/data
USER 10001
CMD ["python", "-m", "uvicorn", "energymind_services.feeder.app:app", "--host", "0.0.0.0", "--port", "8101"]
