# Multi-stage build: wheels are compiled in the builder and only the
# installed packages are copied forward, which keeps the runtime image small.
FROM python:3.11-slim AS builder

WORKDIR /build
COPY requirements.txt .

# Serving does not need mlflow, matplotlib or pytest. Installing the full
# requirements file into a serving image roughly triples its size.
RUN pip install --no-cache-dir --prefix=/install \
        "pandas>=2.0" "numpy>=1.24" "scikit-learn>=1.3" \
        "fastapi>=0.110" "uvicorn>=0.27" "pydantic>=2.0"

FROM python:3.11-slim

# Run as a non-root user. A container that serves an HTTP endpoint as root is
# the kind of thing a security review stops.
RUN useradd --create-home --shell /bin/bash scorer

COPY --from=builder /install /usr/local

WORKDIR /app
COPY --chown=scorer:scorer src/ ./src/
COPY --chown=scorer:scorer sql/ ./sql/

# The model is trained during the build rather than copied in.
#
# artifacts/ is gitignored, so on a fresh clone there is no model.pkl to COPY
# and `docker build` failed outright - the single easiest thing for a reviewer
# to falsify. Training here makes the image self-contained and reproducible from
# the repo alone.
#
# It trains on the synthetic fixture, which is correct for a demo image: no
# credentialed dataset download at build time, and /health reports the fixture
# warning so nobody mistakes the container's scores for results. For a real
# image, mount a trained artifacts/ directory at runtime instead:
#     docker run -v "$PWD/artifacts:/app/artifacts" -p 8000:8000 credit-scorecard
RUN python -m src.train --dataset fixture --no-mlflow --out artifacts \
    && chown -R scorer:scorer artifacts

USER scorer

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request,sys; \
        sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000"]
