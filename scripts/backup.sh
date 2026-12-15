#!/usr/bin/env bash
set -euo pipefail

# ADIGO Production Backup Script (MongoDB, Qdrant Snapshot, Config Metadata)
# Requires an explicit --target-dir argument. Never prints secrets.

TARGET_DIR=""
COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.prod.yml}"
QDRANT_COLLECTION="${QDRANT_COLLECTION_NAME:-adigo_chunks}"
MONGODB_DB="${MONGODB_DATABASE:-adigo}"

usage() {
  echo "Usage: $0 --target-dir <explicit-backup-directory>"
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target-dir)
      TARGET_DIR="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      ;;
  esac
done

if [[ -z "${TARGET_DIR}" || "${TARGET_DIR}" == "/" || "${TARGET_DIR}" == "." ]]; then
  echo "Error: --target-dir must be a specific non-root directory path." >&2
  exit 1
fi

if [[ ! -f "${COMPOSE_FILE}" ]]; then
  echo "Error: Compose file not found: ${COMPOSE_FILE}" >&2
  exit 1
fi

mkdir -p "${TARGET_DIR}/mongodb" "${TARGET_DIR}/qdrant" "${TARGET_DIR}/config"

echo "[1/3] Backing up MongoDB database '${MONGODB_DB}'..."
docker compose -f "${COMPOSE_FILE}" exec -T mongodb \
  mongodump --db "${MONGODB_DB}" --archive --gzip > "${TARGET_DIR}/mongodb/mongodump.archive.gz"

echo "[2/3] Creating Qdrant snapshot for collection '${QDRANT_COLLECTION}'..."
SNAPSHOT_JSON=$(docker compose -f "${COMPOSE_FILE}" exec -T qdrant \
  sh -c "wget -qO- --post-data='' http://127.0.0.1:6333/collections/${QDRANT_COLLECTION}/snapshots")
SNAPSHOT_NAME=$(printf '%s' "${SNAPSHOT_JSON}" | sed -n 's/.*"name":"\([^"]*\)".*/\1/p')
if [[ -z "${SNAPSHOT_NAME}" ]]; then
  echo "Warning: No Qdrant snapshot name returned (collection may not exist yet)." >&2
else
  docker compose -f "${COMPOSE_FILE}" exec -T qdrant \
    sh -c "wget -qO- http://127.0.0.1:6333/collections/${QDRANT_COLLECTION}/snapshots/${SNAPSHOT_NAME}" \
    > "${TARGET_DIR}/qdrant/${SNAPSHOT_NAME}"
fi

echo "[3/3] Recording non-secret deployment metadata..."
cp "${COMPOSE_FILE}" "${TARGET_DIR}/config/"
if [[ -f "deploy/caddy/Caddyfile" ]]; then
  cp "deploy/caddy/Caddyfile" "${TARGET_DIR}/config/"
fi
date -u +"%Y-%m-%dT%H:%M:%SZ" > "${TARGET_DIR}/config/backup_timestamp.txt"

echo "Backup completed cleanly to: ${TARGET_DIR}"
