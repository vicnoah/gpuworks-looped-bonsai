# Looped Bonsai serving image for GPUWorks.
#
# The 7 GiB looped GGUF is *not* baked into the image: it is generated at
# container start from the GGUF that GPUWorks already downloaded
# (GPUWORKS_MODEL_PATH), so the image stays ~6.1 GB and the registry push is a
# single small layer (~15 MB, python3-minimal + the rewriter script).
#
# Measured on RTX 4070 SUPER 12 GB: conversion 6.2 -> 7.1 GiB in ~28 s (disk
# bound), then llama-server loads the derived file normally.
FROM ghcr.io/vicnoah/gpuworks-bonsai-nvidia:prism-b12220-cuda12.8

# python3-minimal is the only dependency the GGUF rewriter needs.
RUN set -eux; \
    if [ -f /etc/apt/sources.list ]; then \
      sed -i 's|http://archive.ubuntu.com/ubuntu|https://mirrors.aliyun.com/ubuntu|g; \
              s|http://security.ubuntu.com/ubuntu|https://mirrors.aliyun.com/ubuntu|g' \
              /etc/apt/sources.list; \
    fi; \
    apt-get update; \
    apt-get install -y --no-install-recommends python3-minimal; \
    rm -rf /var/lib/apt/lists/*; \
    python3 -c 'import struct, sys; print("python3", sys.version.split()[0], "ok")'

COPY tools/loopify_gguf.py /opt/loop/tools/loopify_gguf.py
COPY docker/start-looped.sh /usr/local/bin/start-looped.sh
RUN chmod +x /usr/local/bin/start-looped.sh

ENV LOOP_PASSES=2 \
    LOOP_START=24 \
    LOOP_END=40 \
    LOOP_CACHE=/tmp/looped \
    BONSAI_CTX=32768 \
    BONSAI_KV_TYPE=q4_0 \
    BONSAI_SPECULATIVE=1

ENTRYPOINT ["/usr/local/bin/start-looped.sh"]
