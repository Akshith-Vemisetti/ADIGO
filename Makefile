.PHONY: help backend-install backend-dev backend-test backend-lint backend-typecheck \
	frontend-install frontend-dev frontend-test frontend-lint frontend-build \
	docker-up docker-down docker-logs health

help:
	@echo "ADIGO Development Commands"
	@echo "  make backend-install    Install backend dependencies via uv"
	@echo "  make backend-dev        Run FastAPI backend locally with reload"
	@echo "  make backend-test       Run backend pytest suite"
	@echo "  make backend-lint       Run ruff check and format check"
	@echo "  make backend-typecheck  Run mypy type checking"
	@echo "  make frontend-install   Install frontend npm dependencies"
	@echo "  make frontend-dev       Run Vite frontend dev server"
	@echo "  make frontend-test      Run Vitest frontend tests"
	@echo "  make frontend-lint      Run ESLint and Prettier check"
	@echo "  make frontend-build     Build frontend production bundle"
	@echo "  make docker-up          Start full Docker Compose stack"
	@echo "  make docker-down        Stop Docker Compose stack"
	@echo "  make health             Check backend liveness and readiness"

backend-install:
	cd backend && uv sync --all-extras

backend-dev:
	cd backend && uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

backend-test:
	cd backend && uv run pytest

backend-lint:
	cd backend && uv run ruff check . && uv run ruff format --check .

backend-typecheck:
	cd backend && uv run mypy app tests

frontend-install:
	cd frontend && npm install

frontend-dev:
	cd frontend && npm run dev

frontend-test:
	cd frontend && npm run test

frontend-lint:
	cd frontend && npm run lint && npm run format:check

frontend-build:
	cd frontend && npm run build

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

health:
	curl -s http://localhost:8000/api/v1/health/live
	@echo ""
	curl -s http://localhost:8000/api/v1/health/ready
	@echo ""
