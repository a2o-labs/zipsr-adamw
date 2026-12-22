FROM gcr.io/oss-fuzz-base/base-builder-python:v1@sha256:ed56c9585d45eaa8cd9bb3c42b0e4d622c2e56d7f87221a5efa238c93c5bf8b3
COPY .clusterfuzzlite/requirements-fuzz.txt /tmp/requirements-fuzz.txt
RUN python3 -m pip install --no-cache-dir --require-hashes --no-deps -r /tmp/requirements-fuzz.txt \
    && rm -f /tmp/requirements-fuzz.txt
COPY . $SRC/zipsr-adamw
WORKDIR $SRC/zipsr-adamw
COPY .clusterfuzzlite/build.sh $SRC/
