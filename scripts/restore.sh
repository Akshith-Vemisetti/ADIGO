#!/usr/bin/env bash
set -euo pipefail

# ADIGO Production Restore Script (MongoDB + Qdrant Snapshot)
# Requires explicit --source-dir and either --force or interactive confirmation.

SOURCE_DIR=""
FORCE="false"
COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.prod.yml}"
QDRANT_COLLECTION="${QDRANT_COLLECTION_NAME:-adigo_chunks}"
MONGODB_DB="${MONGODB_DATABASE:-adigo}"

usage() {
  echo "Usage: $0 --source-dir <explicit-backup-directory> [--force]"
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source-dir)
      SOURCE_DIR="${2:-}"
      shift 2
      ;;
    --force)
      FORCE="true"
      shift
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

if [[ -z "${SOURCE_DIR}" || "${SOURCE_DIR}" == "/" || ! -d "${SOURCE_DIR}" ]]; then
  echo "Error: --source-dir must be an existing backup directory." >&2
  exit 1
fi

MONGO_ARCHIVE="${SOURCE_DIR}/mongodb/mongodump.archive.gz"
if [[ ! -f "${MONGO_ARCHIVE}" ]]; then
  echo "Error: Missing MongoDB archive at ${MONGO_ARCHIVE}" >&2
  exit 1
fi

if [[ "${FORCE}" != "true" ]]; then
  echo "WARNING: This will overwrite database '${MONGODB_DB}' and Qdrant collection '${QDRANT_COLLECTION}'."
  read -r -p "Type RESTORE to continue: " CONFIRM
  if [[ "${CONFIRM}" != "RESTORE" ]]; then
    echo "Restore aborted."
    exit 1
  fi
fi

echo "[1/2] Restoring MongoDB database '${MONGODB_DB}'..."
docker compose -f "${COMPOSE_FILE}" exec -T mongodb \
  mongorestore --drop --nsInclude="${MONGODB_DB}.*" --archive --gzip < "${MONGO_ARCHIVE}"

SNAPSHOT_FILE=$(find "${SOURCE_DIR}/qdrant" -maxdepth 1 -type f -name '*.snapshot' | head -n 1 || true)
if [[ -n "${SNAPSHOT_FILE}" ]]; then
  echo "[2/2] Restoring Qdrant snapshot $(basename "${SNAPSHOT_FILE}")..."
  docker compose -f "${COMPOSE_FILE}" cp "${SNAPSHOT_FILE}" qdrant:/tmp/restore.snapshot
  docker compose -f "${COMPOSE_FILE}" exec -T qdrant \
    sh -c "wget -qO- --method=PUT --header='Content-Type: application/json' --body-data='{\"location\":\"file:///tmp/restore.snapshot\"}' http://127.0.0.1:6333/collections/${QDRANT_COLLECTION}/snapshots/recover"
else
  echo "[2/2] No Qdrant snapshot found in ${SOURCE_DIR}/qdrant; skipping Qdrant restore."
fi

echo "Restore completed cleanly from: ${SOURCE_DIR}"
