# VascGraph with its browser interface. See "Docker" in README.md.
#   docker build -t vascgraph .
#   docker run --rm --init -p 127.0.0.1:8200:8200 -v "$PWD:/data" vascgraph

# the full Python image has a C++ compiler; auditwheel adds the OpenMP library to the package
FROM python:3.13 AS build
RUN pip install --no-cache-dir auditwheel patchelf
WORKDIR /source
COPY pyproject.toml CMakeLists.txt README.md LICENSE ./
COPY src src
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /built . && auditwheel repair --wheel-dir /wheels /built/*.whl

FROM python:3.13-slim
# PyTorch finds the vessels in raw images. The default build uses the processor and is much smaller.
# For an NVIDIA card: --build-arg TORCH_INDEX=https://pypi.org/simple, and add --gpus all to docker run.
# To leave it out: --build-arg TORCH=
ARG TORCH=torch>=2.6
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN if [ -n "$TORCH" ]; then pip install --no-cache-dir --index-url "$TORCH_INDEX" "$TORCH"; fi
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl "anthropic>=2.2" && rm -r /wheels

# not the administrator; /cache keeps the downloaded models and any user may write to it
RUN useradd --create-home vascgraph && mkdir -p /data /cache && chmod 1777 /cache
ENV VASCGRAPH_CACHE=/cache
USER vascgraph
WORKDIR /data
VOLUME /cache
EXPOSE 8200
ENTRYPOINT ["vascgraph"]
CMD ["app", "--host", "0.0.0.0", "--port", "8200", "--no-browser"]
