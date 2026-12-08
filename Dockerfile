FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV HF_HOME=/app/comfyui
ENV CUDA_MODULE_LOADING=LAZY

WORKDIR /app

# 1. Установка системных пакетов и Python
RUN apt-get update && apt-get install -y \
    software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y \
    curl \
    python3.13 \
    git \
    build-essential \
    ffmpeg \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# 2. Установка pip и Python-зависимостей (кэшируется, пока не изменится requirements.txt)
RUN curl -sS https://pypa.io | python3.13 && \
    python3.13 -m pip install --no-cache-dir --upgrade pip setuptools wheel && \
    python3.13 -m pip install --no-cache-dir runpod

COPY requirements.txt /app/requirements.txt
RUN python3.13 -m pip install --no-cache-dir --target=/app/site-packages -r /app/requirements.txt

# 3. Скачивание моделей (кэшируется, пока не изменится models_list.txt)
COPY models_list.txt /app/models_list.txt
RUN set -e; \
    while IFS="|" read -r url bucket filename || [ -n "$url" ]; do \
        if [ -n "$url" ] && [ -n "$filename" ]; then \
            mkdir -p "${HF_HOME}/${bucket}" && \
            echo "Downloading ${filename} to ${HF_HOME}/${bucket}/${filename}..." && \
            curl -fL -o "${HF_HOME}/${bucket}/${filename}" "${url}"; \
        fi; \
    done < /app/models_list.txt

# 4. Копирование исходного кода в самом конце (меняется чаще всего)
COPY src /app/src
COPY handler.py /app/handler.py

CMD ["python3.13", "-u", "/app/handler.py"]