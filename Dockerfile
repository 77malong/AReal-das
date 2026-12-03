# SPDX-License-Identifier: Apache-2.0

# Select an Ubuntu 22.04 DTK 26.10 development image with Python 3.12.
ARG BASE_IMAGE=harbor.sourcefind.cn:5443/hcu/admin/base/dtk@sha256:5be259fdc0c16043c311f5f6dfbaad18d436e1a1374e6312a4286a62b12dc4e8
FROM ${BASE_IMAGE}

ARG SGLANG_REF=453edca64008bdaf162bb42dcebda14bd1b4927a
ARG MAX_JOBS=8
ARG SOURCEFIND_INDEX_URL=https://pypi.sourcefind.cn/open/pypi/+simple/

ENV VIRTUAL_ENV=/opt/areal-venv \
    PATH=/opt/areal-venv/bin:$PATH \
    PYTHONPATH="" \
    PYTHONNOUSERSITE=1 \
    ROCM_HOME=/opt/dtk \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /opt/areal-build
RUN grep -qx '26.10' /opt/dtk/.info/version-dev \
    && command -v hipcc \
    && python3.12 -m venv "$VIRTUAL_ENV" \
    && python -m pip install --no-cache-dir --index-url "$SOURCEFIND_INDEX_URL" \
        build ninja setuptools setuptools-rust setuptools-scm wheel

COPY docker/requirements-dtk2610-torch213.txt ./requirements-hcu.txt
RUN python -m pip install --no-cache-dir --no-deps -r requirements-hcu.txt \
    && python -m pip list --format=freeze > constraints.txt

ENV LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/dtk/.hyhal/rocm_smi/lib

COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir --timeout 60 pip==26.2.1
RUN sed '/^ninja==/d' constraints.txt > runtime-constraints.txt \
    && python -m pip install --no-cache-dir --timeout 60 --resume-retries 5 \
        --index-url "$SOURCEFIND_INDEX_URL" -c runtime-constraints.txt -r requirements.txt \
        aiofiles anthropic apache-tvm-ffi==0.1.11 blobfile colorlog compressed-tensors==0.18.0 \
        diffusers distro easydict filelock gguf h5py interegular ipython json5 \
        lark 'llguidance>=1.7.6,<2' mathruler==0.1.0 'mistral-common>=1.11.5' \
        modelscope networkx ninja==1.11.1 numba==0.65.1 nvdlfw-inspect \
        nvidia-ml-py openai==2.6.1 openai-harmony==0.0.4 \
        outlines==0.1.11 partial-json-parser pillow prettytable py-spy pyarrow==25.0.1 pybind11 \
        pytest python-multipart pyzmq qwen-vl-utils redis scipy soundfile sympy \
        tiktoken timm tokenizers==0.22.2 watchfiles word2number xgrammar==0.2.1 \
        xxhash zstandard \
        'nvidia-resiliency-ext @ https://pypi.sourcefind.cn/das_nightly/dtk2610/+f/de2/988fbef3c9027/nvidia_resiliency_ext-0.7.0+dtk2610.torch2130.2611241457.g887e2d-cp312-cp312-linux_x86_64.whl#sha256=de2988fbef3c90276fa68c143c3f5ae432e4fb6e3f3a94d0ad5b31b162deb8e7'

RUN python -c 'from importlib.metadata import version; import torch; assert version("torch") == "2.13.0+dtk2610.2610261432.gefb4e1" and torch.version.hip'
RUN python -c 'from datasets import Dataset; assert Dataset.from_dict({"value": [1]})[0]["value"] == 1'
# Megatron reads the NVRx version at import time.
RUN python -c 'import nvidia_resiliency_ext; print(nvidia_resiliency_ext.__version__)'

RUN git init /opt/sglang-das \
    && git -C /opt/sglang-das fetch --depth=1 https://github.com/HYGON-AI/sglang-das.git "$SGLANG_REF" \
    && git -C /opt/sglang-das checkout --detach FETCH_HEAD \
    && git -C /opt/sglang-das submodule update --init --recursive --depth=1

WORKDIR /opt/sglang-das/python/sglang/kernels/aot
# pos_enc.cu launches up to 512 threads. DTK defaults to 256 without explicit bounds.
RUN sed -i 's/^__global__ void rotary_embedding_kernel(/__global__ __launch_bounds__(512) void rotary_embedding_kernel(/' csrc/elementwise/pos_enc.cu

WORKDIR /opt/sglang-das/python
ARG SGLANG_VERSION=0.5.18
# Install the runtime dependencies above to select the HCU builds of native packages.
RUN short_ref="$(git rev-parse --short=7 HEAD)" \
    && SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG="${SGLANG_VERSION}+g${short_ref}" \
        SGLANG_BUILD_RUST_EXTS=none python -m build --wheel --no-isolation -Cfeatures=all_hip \
    && python -m pip install --no-cache-dir --no-deps dist/*.whl \
    && rm -rf build dist

ENV LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/dtk/.hyhal/lib

# Vendor Triton uses AICC clang for JIT compilation on HCU.
ARG AICC_RESOURCE_SERVER_URL=http://42.228.13.241:18000
RUN cd /tmp \
    && curl --fail --location --retry 5 --retry-delay 2 \
        "${AICC_RESOURCE_SERVER_URL%/}/ai_cc/Nightly/hcu_llvm_installer.sh" -o hcu_llvm_installer.sh \
    && RESOURCE_SERVER_URL="$AICC_RESOURCE_SERVER_URL" \
        bash hcu_llvm_installer.sh --major 2.0.0 --dtk-dir /opt/dtk \
    && grep -E '[[:space:]]2\.0\.0\+dtk2610\.[^[:space:]]+$' /opt/dtk/hcu_llvm.info \
    && /opt/dtk/aillvm/bin/clang-22 --version \
    && rm hcu_llvm_installer.sh

# This revision supports the current Megatron model enum and Transformers RoPE config.
ARG MBRIDGE_REF=0c31cd3c2f96c29f01e7ce80891a1ed899b49fec
RUN python -m pip install --no-cache-dir --no-deps --no-build-isolation \
        "mbridge @ git+https://github.com/ISEEKYAN/mbridge.git@${MBRIDGE_REF}"

# AReaL v2 uses LiteLLM in the data proxy and the Agents SDK in the math workflow.
RUN python -m pip install --no-cache-dir --timeout 60 --resume-retries 5 \
        --index-url "$SOURCEFIND_INDEX_URL" \
        litellm==1.103.0 openai==2.33.0 openai-agents==0.14.8 \
    && python -c 'from agents import Agent, Runner, SQLiteSession; import litellm.llms.anthropic.experimental_pass_through.adapters.transformation'

# Megatron's GatedDeltaNet uses the Triton kernels from FLA.
RUN python -m pip install --no-cache-dir --timeout 60 --resume-retries 5 \
        --index-url "$SOURCEFIND_INDEX_URL" -c /opt/areal-build/runtime-constraints.txt \
        'flash-linear-attention[rocm] @ https://pypi.sourcefind.cn/open/pypi/+f/902/2862f0a238752/flash_linear_attention-0.5.1-py3-none-any.whl#sha256=9022862f0a238752372c81290694b8b2ed1cb2d13fc40d340ffeeb554d6bee5c' \
        'fla-core @ https://pypi.sourcefind.cn/open/pypi/+f/021/50d34aa1e37f6/fla_core-0.5.1-py3-none-any.whl#sha256=02150d34aa1e37f6b8ed9b2feec5d29af93680573e5077ed981238179c11fb06' \
    && python -c 'from fla.ops.gated_delta_rule import chunk_gated_delta_rule'

COPY docker/requirements-dtk2610-torch213-dsa.txt /opt/areal-build/requirements-dsa.txt
# SGLang's HIP DSA indexer imports the TileLang activation quantizer.
RUN python -m pip list --format=freeze > /opt/areal-build/dsa-constraints.txt \
    && python -m pip install --no-cache-dir --timeout 60 --resume-retries 5 \
        --index-url "$SOURCEFIND_INDEX_URL" -c /opt/areal-build/dsa-constraints.txt \
        -r /opt/areal-build/requirements-dsa.txt \
    && python -c 'import tilelang.language'

# The pinned fast Hadamard wheel provides a native kernel for gfx938.
# Use SGLang's Gemma RMSNorm when the vLLM op leaves its output unwritten on HCU.
COPY hcu_areal/third_party/sglang/dsa-hadamard.patch hcu_areal/third_party/sglang/gemma-rmsnorm.patch /opt/areal-build/
RUN for patch_file in /opt/areal-build/dsa-hadamard.patch /opt/areal-build/gemma-rmsnorm.patch; do \
        patch --batch -p1 -d /opt/sglang-das/python < "$patch_file" \
            && patch --batch -p1 -d "$VIRTUAL_ENV/lib/python3.12/site-packages" < "$patch_file" \
            || exit 1; \
    done

# AReaL's Geometry3K reward parses LaTeX answers.
RUN python -m pip install --no-cache-dir --timeout 60 --resume-retries 5 pylatexenc==2.11 \
    && python -c 'from pylatexenc.latex2text import LatexNodes2Text'

# Keep the target argument here so all builds share the installed runtime layers.
WORKDIR /opt/sglang-das/python/sglang/kernels/aot
ARG HCU_TARGET=dual
RUN case "$HCU_TARGET" in \
        dual) export PYTORCH_ROCM_ARCH="gfx936;gfx938" ;; \
        bw1000) export PYTORCH_ROCM_ARCH=gfx936 ;; \
        bw1100) export PYTORCH_ROCM_ARCH=gfx938 ;; \
        *) echo "Unsupported HCU_TARGET: $HCU_TARGET (expected dual, bw1000, or bw1100)" >&2; exit 1 ;; \
    esac \
    && echo "Building SGLang kernels for $HCU_TARGET ($PYTORCH_ROCM_ARCH)" \
    && MAX_JOBS="$MAX_JOBS" python setup_hip.py bdist_wheel \
    && python -m pip install --no-cache-dir --no-deps dist/*.whl \
    && rm -rf build dist \
    && python -c 'from importlib.metadata import version; print({name: version(name) for name in ("torch", "sglang", "sglang-kernel", "awex")})'

# Restore the virtualenv precedence after DTK's shell startup scripts.
RUN printf '%s\n' \
        'case "${PATH-}" in' \
        '    /opt/areal-venv/bin|/opt/areal-venv/bin:*) ;;' \
        '    *) export PATH="/opt/areal-venv/bin${PATH:+:$PATH}" ;;' \
        'esac' > /etc/profile.d/zz-areal-venv.sh \
    && printf '\n%s\n' '. /etc/profile.d/zz-areal-venv.sh' \
        | tee -a /etc/bash.bashrc /root/.bashrc >/dev/null

WORKDIR /workspace/AReal-das
LABEL io.hygon.hcu.target=${HCU_TARGET}
CMD ["/bin/bash"]
