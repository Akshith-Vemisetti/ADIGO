"""Domain errors for document ingestion stages."""


class IngestionError(Exception):
    """Structured error raised during parsing, cleaning, chunking, or indexing."""

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
