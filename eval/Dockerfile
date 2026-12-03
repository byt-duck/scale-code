# Sandbox image for the Task 2 quality evaluation (HumanEval+).
# The agent's shell commands and the scoring of model-written code both run
# inside this image, on an internal Docker network that reaches only the model
# servers.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir anthropic python-dotenv evalplus

# Bake the HumanEval+ problems into the image so runs never need the internet.
RUN mkdir -p /data \
    && python -c "import json; from evalplus.data import get_human_eval_plus; d = get_human_eval_plus(); f = open('/data/HumanEvalPlus.jsonl', 'w'); [f.write(json.dumps(t) + '\n') for t in d.values()]; f.close(); print(len(d), 'problems')" \
    && chmod -R a+rX /data

ENV PYTHONUNBUFFERED=1
