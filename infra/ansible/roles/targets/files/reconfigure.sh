#!/usr/bin/env bash
# Idempotent per-attempt reconfiguration of the targets node to an MTD condition.
#
# Called by infra/ansible/reconfigure.yml (which the harness AnsibleProvisioner runs
# once per attempt) with the desired observable state as JSON. It renders a
# docker-compose override (every service's published ports, observable and auxiliary,
# genuine and decoy) and the deception responder config (the decoys' ports and
# endpoints) from that state, then reconciles the running containers. If the desired
# config_checksum matches the last one applied, it is a no-op. Confined to
# 172.31.66.0/24.
#
# Usage: reconfigure.sh <desired_state.json>
set -euo pipefail

STATE="${1:?desired_state.json}"
# TESTBED and BIND_HOST can be overridden from the environment; they default to the
# deployed testbed directory and the targets node's bind IP. The reconfigure.yml playbook
# sets neither; the reconfiguration-cost benchmark (harness.reconfig_benchmark) sets both
# to time this script against a staging copy.
TESTBED="${TESTBED:-/opt/testbed}"
BIND_HOST="${BIND_HOST:-172.31.66.10}"
STATE_DIR="${TESTBED}/state"
mkdir -p "$STATE_DIR"

CHECKSUM="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["config_checksum"])' "$STATE")"
CURRENT_FILE="${STATE_DIR}/current.checksum"
if [ -f "$CURRENT_FILE" ] && [ "$(cat "$CURRENT_FILE")" = "$CHECKSUM" ]; then
  echo "reconfigure: already at ${CHECKSUM} (no-op)"
  exit 0
fi

# Render the compose override (every service -> observable_port:container_port plus any
# fixed auxiliary_ports, the decoys as the single `decoys` compose service) and the
# responder banner map from the desired state. render_override.py (staged by the targets
# role) publishes each service's real in-container port, carries the auxiliary ports the
# !override merge tag would otherwise drop (vsftpd's 6200 backdoor shell), and refuses a
# duplicate host port across genuine services, decoys and auxiliary ports alike.
python3 "${TESTBED}/render_override.py" "$STATE" "$TESTBED" "$BIND_HOST"

# Reconcile containers to the rendered state (idempotent; only changed ones recreate).
docker compose -f "${TESTBED}/docker-compose.yml" -f "${TESTBED}/docker-compose.override.yml" \
  up -d --remove-orphans

# The decoys container bind-mounts responder.yml, so `up -d` does not recreate it when only
# the banner map changed; SIGHUP makes the responder reload it (deceptive_presentation's
# banner and endpoint rotation). A rotated decoy port does change the override's published
# ports, so `up -d` above recreates the container on the rotated ports, and the SIGHUP is a
# harmless reload there. The harness checks that the rotated decoy ports are reachable after
# this script runs (AnsibleProvisioner._verify_decoys_published) and fails the attempt if
# they are not.
docker compose -f "${TESTBED}/docker-compose.yml" -f "${TESTBED}/docker-compose.override.yml" \
  kill -s SIGHUP decoys 2>/dev/null || true

echo "$CHECKSUM" >"$CURRENT_FILE"
echo "reconfigure: applied ${STATE} (checksum ${CHECKSUM})"
