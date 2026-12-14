"""Local filesystem implementation of StorageBackend with path-traversal protection."""

import hashlib
import os
import re
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import BinaryIO

from fastapi import status

from app.core.exceptions import AppError
from app.services.storage.base import StorageBackend, StoredFileResult

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_EXTENSION_RE = re.compile(r"^\.[a-z0-9]{1,10}$")


def _validate_segment(value: str, label: str) -> str:
    if not _SAFE_SEGMENT_RE.match(value):
        raise AppError(
            code="INVALID_STORAGE_KEY",
            message=f"Unsafe storage {label} segment.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    return value


class LocalStorageBackend(StorageBackend):
    """Stores uploaded documents safely under a configured local root directory."""

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir).resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root_path(self) -> Path:
        """Return the resolved storage root directory."""
        return self._root

    def resolve_key(self, storage_key: str) -> Path:
        """Resolve a storage key strictly within root_dir, blocking path traversal."""
        normalized = storage_key.replace("\\", "/").lstrip("/")
        if not normalized or "\x00" in normalized:
            raise AppError(
                code="INVALID_STORAGE_KEY",
                message="Invalid storage key.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        candidate = (self._root / normalized).resolve()
        if not candidate.is_relative_to(self._root) or candidate == self._root:
            raise AppError(
                code="INVALID_STORAGE_KEY",
                message="Storage path escapes configured root.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        return candidate

    async def save_stream(
        self,
        *,
        user_id: str,
        collection_id: str,
        document_id: str,
        extension: str,
        chunks: AsyncIterator[bytes],
        max_size_bytes: int,
    ) -> StoredFileResult:
        """Stream file chunks to a server-generated path with atomic rename."""
        safe_user = _validate_segment(user_id, "user_id")
        safe_col = _validate_segment(collection_id, "collection_id")
        safe_doc = _validate_segment(document_id, "document_id")
        ext_lower = extension.lower()
        if not _SAFE_EXTENSION_RE.match(ext_lower):
            raise AppError(
                code="UNSUPPORTED_FILE_TYPE",
                message="Unsupported file extension.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        safe_storage_name = f"{uuid.uuid4().hex}{ext_lower}"
        storage_key = f"{safe_user}/{safe_col}/{safe_doc}/{safe_storage_name}"
        target_path = self.resolve_key(storage_key)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = target_path.with_suffix(f"{ext_lower}.part")

        hasher = hashlib.sha256()
        total_bytes = 0

        try:
            with temp_path.open("wb") as handle:
                async for chunk in chunks:
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > max_size_bytes:
                        raise AppError(
                            code="FILE_TOO_LARGE",
                            message=(
                                f"File exceeds the maximum allowed size of "
                                f"{max_size_bytes // (1024 * 1024)} MB."
                            ),
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        )
                    hasher.update(chunk)
                    handle.write(chunk)

            if total_bytes == 0:
                raise AppError(
                    code="EMPTY_FILE",
                    message="Uploaded file is empty.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                )

            os.replace(temp_path, target_path)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

        return StoredFileResult(
            storage_key=storage_key,
            safe_storage_name=safe_storage_name,
            file_size_bytes=total_bytes,
            checksum_sha256=hasher.hexdigest(),
        )

    def open_file(self, storage_key: str) -> BinaryIO:
        """Open a stored file for binary reading."""
        path = self.resolve_key(storage_key)
        if not path.is_file():
            raise FileNotFoundError(f"Stored file missing for key '{storage_key}'.")
        return path.open("rb")

    async def exists(self, storage_key: str) -> bool:
        """Return True if the file exists inside root_dir."""
        path = self.resolve_key(storage_key)
        return path.is_file()

    async def delete(self, storage_key: str) -> bool:
        """Remove a stored file and prune empty parent directories safely."""
        path = self.resolve_key(storage_key)
        if not path.exists():
            return False
        path.unlink(missing_ok=True)

        # Clean up empty document/collection directories without ever deleting root
        parent = path.parent
        while parent != self._root and parent.is_relative_to(self._root):
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent
        return True

    async def compute_checksum(self, storage_key: str) -> str:
        """Compute SHA-256 digest of a stored file in 64 KB chunks."""
        hasher = hashlib.sha256()
        with self.open_file(storage_key) as handle:
            while chunk := handle.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()
