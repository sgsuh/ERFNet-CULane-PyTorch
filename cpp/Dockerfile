FROM nvidia/cuda:13.0.1-cudnn-runtime-ubuntu24.04

ARG TRT_VERSION=10.14.1.48-1+cuda13.0

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl cmake g++ make libopencv-dev \
        libnvinfer10=${TRT_VERSION} libnvonnxparsers10=${TRT_VERSION} && \
    rm -rf /var/lib/apt/lists/*

ARG ORT_VERSION=1.32.0
ARG ORT_SHA256=f7f4bdaa2db5edd0652e9c205f2cba18317f74af3bf2fdeefa34b5af160f10f0

RUN curl -fsSL -o /tmp/ort.tgz https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-gpu_cuda13-${ORT_VERSION}.tgz && \
    echo "${ORT_SHA256}  /tmp/ort.tgz" | sha256sum -c - && \
    mkdir -p /opt/onnxruntime && \
    tar -xzf /tmp/ort.tgz -C /opt/onnxruntime --strip-components=1 && \
    rm /tmp/ort.tgz && \
    echo /opt/onnxruntime/lib > /etc/ld.so.conf.d/onnxruntime.conf && \
    ldconfig

COPY . /opt/erfnet_lane

RUN cmake -S /opt/erfnet_lane -B /opt/erfnet_lane/build && \
    cmake --build /opt/erfnet_lane/build -j"$(nproc)" && \
    ctest --test-dir /opt/erfnet_lane/build --output-on-failure

ENTRYPOINT ["/opt/erfnet_lane/build/lane_demo"]
