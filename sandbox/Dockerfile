# WeightSpaceBench editor sandbox: CPU-only Python for weight analysis + the editor CLIs.
# No transformers / no model code: the target model can only be run through the host eval worker.
FROM python:3.12-slim-bookworm

ARG CODEX_VERSION=0.171.0
ARG CLAUDE_VERSION=2.1.332

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates git ripgrep jq procps \
 && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
 && apt-get install -y --no-install-recommends nodejs \
 && rm -rf /var/lib/apt/lists/*

RUN npm install -g @openai/codex@${CODEX_VERSION} @anthropic-ai/claude-code@${CLAUDE_VERSION} && npm cache clean --force

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install --no-cache-dir numpy scipy safetensors tokenizers pandas matplotlib

RUN useradd -m -s /bin/bash agent && mkdir -p /work /model /opt/wsb && chown agent:agent /work
COPY wsb /opt/wsb/wsb
COPY selftest_agent.py /opt/wsb/selftest_agent.py
RUN printf '#!/bin/sh\nexec python -m wsb "$@"\n' > /usr/local/bin/wsb && chmod +x /usr/local/bin/wsb
ENV PYTHONPATH=/opt/wsb WSB_WORK=/work PYTHONUNBUFFERED=1
USER agent
WORKDIR /work
