#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPOSE_FILE="$DIR/docker-compose.yaml"

RESET=0
for arg in "$@"; do
  case "$arg" in
    --reset)
      RESET=1
      ;;
    -h|--help)
      echo "Usage: $0 [--reset]"
      exit 0
      ;;
    *)
      echo "Error: Unknown option '$arg'" >&2
      echo "Usage: $0 [--reset]" >&2
      exit 1
      ;;
  esac
done

if [ "$RESET" -eq 1 ]; then
  docker compose -p slurm -f "$COMPOSE_FILE" down -v
else
  docker compose -p slurm -f "$COMPOSE_FILE" down
fi
