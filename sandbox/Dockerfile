# Supply a digest-pinned python:3.12-slim base at build time.
ARG PYTHON_IMAGE
FROM ${PYTHON_IMAGE}
LABEL experiment.worker.protocol="2"
COPY worker.py /worker.py
RUN chmod 0444 /worker.py
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 65534:65534
WORKDIR /tmp
ENTRYPOINT ["python", "-I", "-B", "/worker.py"]
