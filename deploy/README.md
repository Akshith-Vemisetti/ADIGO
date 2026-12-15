# ADIGO Production Deployment & Operations Guide (Phase 7 Preparation)

> **Note:** Phase 7 prepares all deployment artifacts, scripts, and hardening. Actual cloud provisioning and deployment occur in Phase 8 only after explicit user approval.

## Target Architecture (Oracle Cloud Always Free Ampere ARM64 VM)

- **Reverse Proxy:** Caddy (`deploy/caddy/Caddyfile`) exposing only ports `80` and `443` with automatic HTTPS, security headers, and `/metrics` blocked (`403`) from public internet traffic.
- **Application Services:** `backend` (FastAPI + Uvicorn, non-root `appuser`), `worker` (ARQ ingestion worker, non-root `appuser`), `frontend` (Vite static build served by `nginxinc/nginx-unprivileged:1.27-alpine` on internal port `8080`).
- **Internal Data Services (no public ports):** `mongodb` (`mongo:8.0`), `qdrant` (`qdrant/qdrant:v1.13.4`), `redis` (`redis:7.4-alpine` with AOF persistence and `256mb` LRU cap).
- **Log Rotation:** `json-file` driver (`max-size: 10m`, `max-file: 3`) on all services.

## Configuration

1. Copy `.env.production.example` to `.env` on the target host and replace all `REPLACE_WITH_*` placeholders.
2. Generate a 64-character random JWT secret: `openssl rand -hex 32`.
3. Set `PUBLIC_REGISTRATION_ENABLED=false` for private/demo deployments or `true` with conservative rate limits.
4. Validate configuration before starting:
   ```bash
   docker compose -f docker-compose.prod.yml config -q
   ```

## ARM64 Compatibility & Fallback Architecture

- **Official Images:** `mongo:8.0`, `redis:7.4-alpine`, `qdrant/qdrant:v1.13.4`, `caddy:2.9-alpine`, and `nginxinc/nginx-unprivileged:1.27-alpine` all publish native `linux/arm64` manifests.
- **Custom Images:** `backend/Dockerfile` (`python:3.11-slim` + `uv` + `fastembed` / `onnxruntime`) and `frontend/Dockerfile.prod` (`node:22-alpine`) support `linux/arm64` via Buildx (`--platform linux/amd64,linux/arm64`).
- **Fallback Managed-Services Architecture (if self-hosted ARM64 is not used):**
  - **Database:** MongoDB Atlas Free Tier (`M0`) via `MONGODB_URL=mongodb+srv://...`
  - **Vector Store:** Qdrant Cloud Free Tier via `QDRANT_URL=https://...` and `QDRANT_API_KEY`
  - **Cache & Queue:** Upstash Redis Free Tier via `REDIS_URL=rediss://...`
  - **Compute:** Separately hosted backend/worker container + static frontend CDN.

## Backup, Restore & Rollback

### Backup
```bash
./scripts/backup.sh --target-dir /var/backups/adigo/$(date +%Y%m%d-%H%M%S)
```
Backs up MongoDB (`mongodump --archive --gzip`), Qdrant collection snapshot, and non-secret Compose/Caddy configs.

### Restore
```bash
./scripts/restore.sh --source-dir /var/backups/adigo/<timestamp>
```
Prompts for `RESTORE` confirmation (or pass `--force` for non-interactive automation).

### Safe Upgrade & Rollback Sequence
1. Run `./scripts/backup.sh --target-dir <pre-upgrade-dir>`.
2. Pull/build the new release and run `docker compose -f docker-compose.prod.yml up -d --build`.
3. Verify with `./scripts/verify_deploy.sh https://<your-domain>`.
4. To roll back: check out the previous Git tag/commit, run `docker compose -f docker-compose.prod.yml up -d --build`, and if schema/data changed, restore from `<pre-upgrade-dir>` using `./scripts/restore.sh`.
