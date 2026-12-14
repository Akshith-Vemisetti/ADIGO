"""Abstract storage backend interface for document files."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO


@dataclass(frozen=True, slots=True)
class StoredFileResult:
    """Metadata produced when a streamed upload is safely persisted."""

    storage_key: str
    safe_storage_name: str
    file_size_bytes: int
    checksum_sha256: str


class StorageBackend(ABC):
    """Storage interface decoupling file persistence from local paths vs object storage."""

    @abstractmethod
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
        """Stream bytes to storage, computing checksum and enforcing size limits."""

    @abstractmethod
    def open_file(self, storage_key: str) -> BinaryIO:
        """Open a stored file as a binary read stream."""

    @abstractmethod
    async def exists(self, storage_key: str) -> bool:
        """Return True if the file referenced by storage_key exists."""

    @abstractmethod
    async def delete(self, storage_key: str) -> bool:
        """Delete the file referenced by storage_key; return True if removed."""

    @abstractmethod
    async def compute_checksum(self, storage_key: str) -> str:
        """Calculate the SHA-256 hex digest of an existing stored file."""

    @abstractmethod
    def resolve_key(self, storage_key: str) -> Path:
        """Safely resolve an internal storage key (never expose externally)."""
