# syntax=docker/dockerfile:1
#
# LINC Vesuvius, Track A (3D ink detection): reproducible Linux x86_64 image.
#
#   docker build --platform linux/amd64 -t linc-vesuvius:track-a .
#   docker run --rm --gpus all linc-vesuvius:track-a                      # CPU-safe test suite
#   docker run --rm --gpus all -v "$PWD/data:/data" linc-vesuvius:track-a \
#       python -m linc_vesuvius.eval_pherc0841 --device cuda ...           # README "Evaluate"
#
# Stack (every input pinned):
#   CUDA 12.4.1 base (Ubuntu 22.04)  ->  CPython 3.14.6 (uv 0.13.5)  ->  PyTorch 2.12.1 (cu126 wheel)
#   ->  vc_reader 0.1.0 CPU wheel + vesuvius 0.2.4, both built from ScrollPrize/villa @ 7b71d139, plus the
#       vendored PR #2877 surface_benchmark.py (sha256-checked)  ->  linc_vesuvius (this repository).
#
# CUDA: PyTorch publishes no cu124 wheel for torch 2.12 on Python 3.14 (villa's `vesuvius` requires 3.14),
# so the image installs the cu126 wheel. It bundles its own CUDA 12.6 runtime, cuDNN and NCCL, and CUDA 12
# minor-version compatibility runs it on any driver that accepts this CUDA 12.4 base (R550 or newer).
#
# No secrets: every download is public and anonymous. No build arg takes a token, and no credentials, data
# or model weights are baked in. Mount data at /data ($VESUVIUS_DATA) at run time.

ARG CUDA_IMAGE=nvidia/cuda:12.4.1-base-ubuntu22.04@sha256:0f6bfcbf267e65123bcc2287e2153dedfc0f24772fb5ce84afe16ac4b2fada95
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.5@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff
ARG PYTHON_VERSION=3.14.6

FROM ${UV_IMAGE} AS uv

# ------------------------------------------------------------------------------------------------------------
# Stage 1: build the wheels that need a compiler (vc_reader CPU-only, vesuvius, numcodecs)
# ------------------------------------------------------------------------------------------------------------
FROM ${CUDA_IMAGE} AS wheels
ARG PYTHON_VERSION
ARG VILLA_COMMIT=7b71d1392ce4a107cc6fe25268beae66f2ba6b33
ARG SURFACE_BENCHMARK_SHA256=0c4c0d8ad0cc96c62c5ac90625bd81306925c6956a54292ef80c003829bbffdc
# zarr 2.18.7 needs numcodecs<0.16, and no release in that range ships a cp314 Linux wheel.
ARG NUMCODECS_VERSION=0.15.2

ENV DEBIAN_FRONTEND=noninteractive \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_NO_CACHE=1 \
    CC=gcc-12 \
    CXX=g++-12

COPY --from=uv /uv /usr/local/bin/uv

# vc_reader's native closure (CMakeLists.txt @ VILLA_COMMIT): nlohmann_json, libcurl, zlib, SQLite >= 3.24,
# C++20 and C23. scikit-build-core fetches CMake >= 3.28 into the isolated build environment itself.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential ca-certificates g++-12 gcc-12 git libcurl4-openssl-dev libsqlite3-dev \
        ninja-build nlohmann-json3-dev pkg-config zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

RUN uv python install "${PYTHON_VERSION}" \
    && uv venv --seed --python "${PYTHON_VERSION}" /opt/build

# ScrollPrize/villa at the exact pinned commit (shallow fetch by SHA, then verified).
RUN git init -q /opt/villa \
    && git -C /opt/villa remote add origin https://github.com/ScrollPrize/villa.git \
    && git -C /opt/villa fetch -q --depth 1 origin "${VILLA_COMMIT}" \
    && git -C /opt/villa checkout -q --detach FETCH_HEAD \
    && test "$(git -C /opt/villa rev-parse HEAD)" = "${VILLA_COMMIT}"

# PR #2877's benchmark is not in the pinned commit. Add the vendored, byte-identical copy and verify it.
COPY third_party/villa/surface_benchmark.py /opt/villa/vesuvius/src/vesuvius/ink_detection/stos/surface_benchmark.py
RUN echo "${SURFACE_BENCHMARK_SHA256}  /opt/villa/vesuvius/src/vesuvius/ink_detection/stos/surface_benchmark.py" \
        | sha256sum -c -

RUN /opt/build/bin/python -m pip wheel --no-deps --wheel-dir /wheels \
        --config-settings=cmake.define.VC_READER_ENABLE_CUDA=OFF /opt/villa/vc_reader \
    && env -u VERSION /opt/build/bin/python -m pip wheel --no-deps --wheel-dir /wheels /opt/villa/vesuvius \
    && /opt/build/bin/python -m pip wheel --no-deps --no-binary numcodecs --wheel-dir /wheels \
        "numcodecs==${NUMCODECS_VERSION}" \
    && ls -l /wheels

# ------------------------------------------------------------------------------------------------------------
# Stage 2: runtime
# ------------------------------------------------------------------------------------------------------------
FROM ${CUDA_IMAGE} AS runtime
ARG PYTHON_VERSION
ARG TORCH_SPEC="torch==2.12.1+cu126"
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126

ENV DEBIAN_FRONTEND=noninteractive \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_NO_CACHE=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:${PATH} \
    PYTHONUNBUFFERED=1 \
    VESUVIUS_DATA=/data

COPY --from=uv /uv /usr/local/bin/uv

# Shared libraries the vc_reader extension links against (same Ubuntu release as the build stage).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libcurl4 libgomp1 libsqlite3-0 zlib1g \
    && rm -rf /var/lib/apt/lists/*

RUN uv python install "${PYTHON_VERSION}" \
    && uv venv --python "${PYTHON_VERSION}" /opt/venv

# Torch has a layer of its own, so it is downloaded once and survives source changes. Only torch comes from the
# PyTorch index; unsafe-best-match lets its dependencies resolve from PyPI too.
RUN uv pip install --python /opt/venv/bin/python \
        --index-url https://pypi.org/simple --extra-index-url "${TORCH_INDEX}" --index-strategy unsafe-best-match \
        "${TORCH_SPEC}"

COPY --from=wheels /wheels /wheels

WORKDIR /workspace/linc-vesuvius
COPY pyproject.toml README.md LICENSE LICENSE.villa ./
COPY linc_vesuvius ./linc_vesuvius
COPY scripts ./scripts
COPY tests ./tests
COPY third_party ./third_party

# A single resolution. The villa wheels are passed by path, so they win over PyPI's unrelated `vesuvius`
# distribution. Torch is restated exactly, so the cu126 build is never swapped out. The constraints pin
# vesuvius's own loose dependencies to villa's uv.lock at VILLA_COMMIT.
RUN printf '%s\n' "pillow==11.3.0" "pynrrd==1.1.4" "pyyaml==6.0.3" "cachetools==7.1.4" > /tmp/constraints.txt \
    && uv pip install --python /opt/venv/bin/python \
        --index-url https://pypi.org/simple --extra-index-url "${TORCH_INDEX}" --index-strategy unsafe-best-match \
        --constraint /tmp/constraints.txt \
        "${TORCH_SPEC}" /wheels/*.whl ".[test]" \
    && uv pip check --python /opt/venv/bin/python \
    && rm -f /tmp/constraints.txt

# Fail the build unless the evaluator imports against the pinned villa plus the vendored benchmark.
RUN python - <<'PY'
import hashlib, inspect, torch, vc_reader, vesuvius
import vesuvius.ink_detection.stos.surface_benchmark as sb
import linc_vesuvius.eval_pherc0841  # noqa: F401
src = inspect.getsourcefile(sb)
digest = hashlib.sha256(open(src, "rb").read()).hexdigest()
assert digest == "0c4c0d8ad0cc96c62c5ac90625bd81306925c6956a54292ef80c003829bbffdc", digest
assert torch.__version__ == "2.12.1+cu126", torch.__version__
print("torch", torch.__version__, "| CUDA runtime", torch.version.cuda, "| vesuvius", vesuvius.__file__)
PY

CMD ["python", "-m", "pytest", "-q"]
