#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-all}"

case "$TARGET" in
  all)
    bash "$DIR/slurm/up.sh"
    bash "$DIR/kwok/create_cluster.sh"
    ;;
  hpc)
    bash "$DIR/slurm/up.sh"
    ;;
  k8s)
    bash "$DIR/kwok/create_cluster.sh"
    ;;
  -h|--help)
    echo "Usage: $0 [all|hpc|k8s]"
    exit 0
    ;;
  *)
    echo "Error: Unknown target '$TARGET'" >&2
    echo "Usage: $0 [all|hpc|k8s]" >&2
    exit 1
    ;;
esac
