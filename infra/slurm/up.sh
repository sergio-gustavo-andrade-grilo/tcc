#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$DIR/../.." && pwd)"
COMPOSE_FILE="$DIR/docker-compose.yaml"
MUNGE_KEY="$DIR/credentials/munge/munge.key"
KWOK_DIR="$ROOT_DIR/infra/kwok"
TIMEOUT_SECONDS="${SLURM_WAIT_TIMEOUT:-120}"

if [ -d "$MUNGE_KEY" ]; then
  echo "Error: $MUNGE_KEY is a directory (likely created by a prior Docker mount). Remove it and re-run." >&2
  exit 1
fi

if [ ! -f "$MUNGE_KEY" ]; then
  echo ">> Generating munge key at $MUNGE_KEY"
  mkdir -p "$(dirname "$MUNGE_KEY")"
  dd if=/dev/urandom bs=1 count=1024 of="$MUNGE_KEY" status=none
  chmod 600 "$MUNGE_KEY"
fi

echo ">> Starting Slurm Compose project (project: slurm)"
docker compose -p slurm -f "$COMPOSE_FILE" up -d --build

echo ">> Waiting up to ${TIMEOUT_SECONDS}s for all Slurm compute nodes to become idle..."
deadline=$((SECONDS + TIMEOUT_SECONDS))
nodes_ready=0

while [ "$SECONDS" -lt "$deadline" ]; do
  failed_services="$(docker compose -p slurm -f "$COMPOSE_FILE" ps -a --format '{{.Service}} {{.State}}' 2>/dev/null | awk '$2 == "exited" || $2 == "dead" {print $1}')"
  if [ -n "$failed_services" ]; then
    echo "Error: Slurm service(s) exited unexpectedly: $failed_services" >&2
    docker compose -p slurm -f "$COMPOSE_FILE" logs --tail=50 $failed_services >&2 || true
    exit 1
  fi

  nodes_output="$(docker compose -p slurm -f "$COMPOSE_FILE" exec -T controller sinfo -h -N -o "%n %t" 2>/dev/null | tr -d '\r' || true)"
  if [ -n "$nodes_output" ]; then
    all_idle=1
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      if ! [[ "$line" =~ ^[[:alnum:]_-]+[[:space:]]+idle$ ]]; then
        all_idle=0
        break
      fi
    done <<< "$nodes_output"

    if [ "$all_idle" -eq 1 ]; then
      nodes_ready=1
      break
    fi
  fi
  sleep 2
done

if [ "$nodes_ready" -ne 1 ]; then
  echo "Error: Timed out after ${TIMEOUT_SECONDS}s waiting for all Slurm compute nodes to reach 'idle' state." >&2
  echo "Current sinfo output:" >&2
  docker compose -p slurm -f "$COMPOSE_FILE" exec -T controller sinfo -N -o "%N %t %E" 2>&1 || true
  echo >&2
  echo "Inspect container logs with:" >&2
  echo "  docker compose -p slurm -f \"$COMPOSE_FILE\" logs --tail=100 controller compute-1 compute-2" >&2
  exit 1
fi

echo ">> All compute nodes are idle:"
docker compose -p slurm -f "$COMPOSE_FILE" exec -T controller sinfo -N -o "%N %c %m %t"

version_str="$(docker compose -p slurm -f "$COMPOSE_FILE" exec -T controller sinfo --version | tr -d '\r')"
echo ">> Detected Slurm version: $version_str"
if [[ "$version_str" =~ ([0-9]+)\.([0-9]+) ]]; then
  major="${BASH_REMATCH[1]}"
  minor="${BASH_REMATCH[2]}"
  if [ "$major" -lt 25 ] || { [ "$major" -eq 25 ] && [ "$minor" -lt 11 ]; }; then
    echo "Error: Slurm >= 25.11 is required for native OpenMetrics, found $version_str." >&2
    exit 1
  fi
else
  echo "Error: Could not parse Slurm version from: $version_str" >&2
  exit 1
fi

echo ">> Verifying OpenMetrics endpoint at http://localhost:6817/metrics/nodes"
metrics_ok=0
for _ in $(seq 1 10); do
  if curl -fsS "http://localhost:6817/metrics/nodes" | grep -q "slurm_nodes"; then
    metrics_ok=1
    break
  fi
  sleep 1
done

if [ "$metrics_ok" -ne 1 ]; then
  echo "Error: OpenMetrics endpoint http://localhost:6817/metrics/nodes did not return 'slurm_nodes'." >&2
  echo "Inspect controller logs with:" >&2
  echo "  docker compose -p slurm -f \"$COMPOSE_FILE\" logs --tail=100 controller" >&2
  exit 1
fi
echo ">> OpenMetrics endpoint is responding with slurm_nodes"

echo ">> Reloading Prometheus in infra/kwok/docker-compose.yaml"
mkdir -p "$KWOK_DIR/.generated/targets"
docker compose -f "$KWOK_DIR/docker-compose.yaml" up -d --force-recreate prometheus
echo ">> Slurm HPC cluster is up and integrated with Prometheus"
