FROM ubuntu:latest

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        curl \
        munge \
        slurm-client \
        python3 \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /etc/munge /run/munge /etc/slurm

COPY script.sh /script.sh
RUN chmod +x /script.sh

ENTRYPOINT ["/script.sh"]
