FROM python:3.12-slim-bookworm
COPY install.sh /opt/install.sh
RUN bash /opt/install.sh && rm /opt/install.sh && pip install --no-cache-dir httpx==0.29.0
RUN skopeo copy -q docker://docker.io/curlimages/curl@sha256:08e466006f0860e54fc299378de998935333e0e130a15f6f98482e9f8dab3058 docker-archive:/var/lib/rancher/k3s/agent/images/curl.tar:docker.io/curlimages/curl:8.5.0
RUN install -d -m 700 /gym
WORKDIR /gym
CMD ["sleep", "infinity"]
