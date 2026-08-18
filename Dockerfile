# syntax=docker/dockerfile:1.6
# Multi-stage image for headless evaluation of the AMR engine.
# Stage "build" compiles with -Werror and runs GoogleTest.
# Stage "valgrind" optionally re-runs the demo under Memcheck.
# Stage "runtime" is a slim image with the demo binary + Python harness.

ARG UBUNTU_VERSION=24.04

FROM ubuntu:${UBUNTU_VERSION} AS deps
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        git \
        libeigen3-dev \
        ninja-build \
        python3 \
        python3-pip \
        python3-venv \
        valgrind \
    && rm -rf /var/lib/apt/lists/*

FROM deps AS build
WORKDIR /src
COPY CMakeLists.txt .
COPY cmake cmake
COPY src src
COPY tests tests
COPY configs configs
COPY python python
COPY benchmarks benchmarks

RUN cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DAMR_BUILD_TESTS=ON \
        -DAMR_BUILD_DEMO=ON \
    && cmake --build build --parallel \
    && ctest --test-dir build --output-on-failure --parallel 4

FROM build AS valgrind
# Valgrind-clean check of the demo binary (no tests, no Python).
RUN valgrind --leak-check=full --show-leak-kinds=all --track-origins=yes \
        --error-exitcode=99 --quiet \
        ./build/src/amr_engine --ticks 200 --quiet

FROM ubuntu:${UBUNTU_VERSION} AS runtime
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        libstdc++6 \
        python3 \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/amr
COPY --from=build /src/build/src/amr_engine /usr/local/bin/amr_engine
COPY --from=build /src/python /opt/amr/python
COPY --from=build /src/benchmarks /opt/amr/benchmarks
COPY --from=build /src/configs /opt/amr/configs

ENTRYPOINT ["amr_engine"]
CMD ["--help"]
