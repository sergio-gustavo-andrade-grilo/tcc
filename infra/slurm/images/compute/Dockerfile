FROM ubuntu:latest

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        munge \
        slurmd \
        slurm-client \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /etc/munge /run/munge /etc/slurm /var/log/slurm /var/spool/slurmd

COPY script.sh /script.sh
RUN chmod +x /script.sh

ENTRYPOINT ["/script.sh"]
