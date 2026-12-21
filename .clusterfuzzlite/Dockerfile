FROM gcr.io/oss-fuzz-base/base-builder-python:v1
RUN python3 -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch" \
    && python3 -m pip install --no-cache-dir "atheris>=2.3"
COPY . $SRC/zipsr-adamw
WORKDIR $SRC/zipsr-adamw
COPY .clusterfuzzlite/build.sh $SRC/
