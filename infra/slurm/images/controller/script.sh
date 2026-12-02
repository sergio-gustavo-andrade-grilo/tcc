#!/usr/bin/env bash
set -euo pipefail

setup_munge() {
    cp /tmp/munge.key /etc/munge/munge.key
    chown munge:munge /etc/munge/munge.key
    chown -R munge:munge /etc/munge /run/munge
    chmod 400 /etc/munge/munge.key
}

setup_slurm() {
    chown -R slurm:slurm /var/spool/slurmctld /var/log/slurm
}

setup_munge
setup_slurm

su -s /bin/bash munge -c "munged --foreground" &
exec slurmctld -D
