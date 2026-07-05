FROM python:3.9-slim
WORKDIR /workspace
COPY . /workspace
RUN apt-get update && apt-get install -y ffmpeg libsm6 libxext6 && rm -rf /var/lib/apt/lists/*
RUN pip install --upgrade pip
RUN pip install -r requirements.txt
# Note: Install torch according to your target (CPU/GPU) -- override in Docker build if needed
CMD ["bash"]
