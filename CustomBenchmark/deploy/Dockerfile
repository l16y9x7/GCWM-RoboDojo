# Migration image: pinned, already-installed Isaac dependencies are reused.
# Verify the local image ID with tools/deploy_image.py before building.
# A clean SDK source build and full dependency lock are separate follow-up work.
ARG DEPENDENCY_IMAGE=robodojo-go-sim:score-f8a2372-v2-fbe5c8167236
FROM ${DEPENDENCY_IMAGE}
LABEL org.custombenchmark.id="custom10" org.custombenchmark.version="0.1.0" \
      org.custombenchmark.dependency-image-id="sha256:938415e75af66c84f55aab816ed64dfce4d17713d69bbd3c1b2e22770d348bd8"

SHELL ["/bin/bash", "-c"]
WORKDIR /opt
COPY deploy/relocate_sdk.py /opt/relocate_sdk.py
RUN /root/miniconda3/envs/RoboDojo/bin/python /opt/relocate_sdk.py

# The legacy conda environment name is retained explicitly as dependency state.
# The environment's SDK modules live under /opt/custom-benchmark-sdk after migration.
ENV PATH=/root/miniconda3/envs/RoboDojo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONPATH=/opt/CustomBenchmark/src \
    CUSTOM_BENCHMARK_ROOT=/opt/CustomBenchmark \
    CUSTOM_BENCHMARK_ASSETS_ROOT=/benchmark-assets
WORKDIR /opt/CustomBenchmark
COPY . /opt/CustomBenchmark/
RUN python -m pip install --no-index --no-deps /opt/CustomBenchmark/deploy/wheels/websockets-14.2-*.whl
RUN test ! -d /workspace/RoboDojo && \
    python -c "import importlib.util; s=importlib.util.find_spec('isaaclab'); assert s and s.origin.startswith('/opt/custom-benchmark-sdk/'); print(s.origin)" && \
    python -c "import websockets,pydantic,msgpack_numpy; print('websockets',websockets.__version__,'pydantic',pydantic.__version__); from custom_benchmark.adapters.xpolicylab import enable_xpolicylab; enable_xpolicylab(); from client_server.ws.model_client import WsModelClient; print(WsModelClient.__module__)"
ENTRYPOINT []
CMD ["python", "-m", "custom_benchmark.cli", "--help"]
