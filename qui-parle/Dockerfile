FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir "wyoming==1.5.4" "aiohttp>=3.9" "numpy<2.3" "sherpa-onnx>=1.10"

# Modele d'empreinte vocale (WeSpeaker ResNet34, environ 25 Mo)
RUN mkdir -p /models \
 && curl -fL -o /models/speaker.onnx \
    https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx

WORKDIR /app
COPY qui_parle.py /app/qui_parle.py

CMD ["python", "-u", "/app/qui_parle.py"]
