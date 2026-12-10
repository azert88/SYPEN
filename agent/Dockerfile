# EnergyMind agent service. No test, no test double and no `.env` in the image: secrets come from the environment.
FROM python:3.14-slim

WORKDIR /app
COPY contracts /src/contracts
RUN pip install --no-cache-dir /src/contracts
COPY agent/pyproject.toml /app/
COPY agent/energymind_agent /app/energymind_agent
COPY agent/energymind_testbench /app/energymind_testbench
COPY agent/configs /app/configs
COPY agent/scenarios /app/scenarios
RUN pip install --no-cache-dir "/app[postgres]"
ENV EM_HOST=0.0.0.0 EM_PORT=8000 EM_DATA_DIR=/data
# /data must belong to the service user (an empty named volume takes this ownership on first use)
RUN mkdir -p /data && chown 10001:10001 /data
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["python", "-m", "energymind_agent.service"]
