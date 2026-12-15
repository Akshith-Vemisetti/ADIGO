#!/usr/bin/env bash
set -euo pipefail

# ADIGO Deployment Verification Script (checks health, readiness, and metrics protection)

BASE_URL="${1:-http://localhost}"

echo "[1/4] Checking liveness: ${BASE_URL}/api/v1/health/live"
curl -fsS "${BASE_URL}/api/v1/health/live"
echo ""

echo "[2/4] Checking readiness: ${BASE_URL}/api/v1/health/ready"
curl -fsS "${BASE_URL}/api/v1/health/ready"
echo ""

echo "[3/4] Verifying /metrics is blocked on public proxy..."
METRICS_CODE=$(curl -s -o /dev/null -w "%{http_code}" "${BASE_URL}/metrics")
if [[ "${METRICS_CODE}" == "200" ]]; then
  echo "WARNING: /metrics returned 200 publicly! Restrict /metrics in reverse proxy." >&2
  exit 1
fi
echo "/metrics returned HTTP ${METRICS_CODE} (protected)."

echo "[4/4] Checking Docker Compose service status..."
docker compose -f docker-compose.prod.yml ps
echo "Deployment verification passed."
