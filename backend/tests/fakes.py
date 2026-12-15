"""In-memory async MongoDB collection/database fakes for isolated unit tests."""

import re
from copy import deepcopy
from datetime import datetime
from types import SimpleNamespace
from typing import Any

from bson import ObjectId
from pymongo import ASCENDING, ReturnDocument
from pymongo.errors import DuplicateKeyError

from app.models.user import ensure_utc


def _resolve_field(doc: dict[str, Any], key: str) -> Any:
    if "." not in key:
        return doc.get(key)
    head, tail = key.split(".", 1)
    container = doc.get(head)
    if isinstance(container, list):
        return [item.get(tail) for item in container if isinstance(item, dict) and tail in item]
    if isinstance(container, dict):
        return _resolve_field(container, tail)
    return None


def _matches_filter(doc: dict[str, Any], query: dict[str, Any]) -> bool:
    for key, expected in query.items():
        actual = _resolve_field(doc, key)
        if "." in key and isinstance(doc.get(key.split(".", 1)[0]), list):
            if not isinstance(actual, list) or expected not in actual:
                return False
            continue
        if isinstance(expected, dict):
            if "$gt" in expected:
                rhs = expected["$gt"]
                if actual is None:
                    return False
                lhs = ensure_utc(actual) if isinstance(actual, datetime) else actual
                rhs_val = ensure_utc(rhs) if isinstance(rhs, datetime) else rhs
                if not (lhs > rhs_val):
                    return False
            if "$gte" in expected:
                rhs = expected["$gte"]
                if actual is None:
                    return False
                lhs = ensure_utc(actual) if isinstance(actual, datetime) else actual
                rhs_val = ensure_utc(rhs) if isinstance(rhs, datetime) else rhs
                if not (lhs >= rhs_val):
                    return False
            if "$ne" in expected and actual == expected["$ne"]:
                return False
            if "$in" in expected and actual not in expected["$in"]:
                return False
            if "$regex" in expected:
                if not isinstance(actual, str):
                    return False
                flags = re.IGNORECASE if "i" in str(expected.get("$options", "")) else 0
                if not re.search(str(expected["$regex"]), actual, flags):
                    return False
        elif isinstance(actual, list) and not isinstance(expected, list):
            if expected not in actual:
                return False
        else:
            if actual != expected:
                return False
    return True


def _apply_update(
    doc: dict[str, Any],
    update: dict[str, Any],
    array_filters: list[dict[str, Any]] | None = None,
) -> None:
    if "$set" in update:
        for key, val in update["$set"].items():
            if ".$[" in key and array_filters:
                prefix, rest = key.split(".$[", 1)
                identifier, field = rest.split("].", 1)
                items = doc.get(prefix)
                if isinstance(items, list):
                    filter_cond: dict[str, Any] = {}
                    for af in array_filters:
                        for af_key, af_val in af.items():
                            if af_key.startswith(f"{identifier}."):
                                filter_cond[af_key.split(".", 1)[1]] = af_val
                    for item in items:
                        if isinstance(item, dict) and all(
                            item.get(fk) == fv for fk, fv in filter_cond.items()
                        ):
                            item[field] = deepcopy(val)
            else:
                doc[key] = deepcopy(val)
    if "$inc" in update:
        for key, delta in update["$inc"].items():
            doc[key] = int(doc.get(key, 0)) + int(delta)
    if "$pull" in update:
        for key, pull_val in update["$pull"].items():
            items = doc.get(key)
            if isinstance(items, list):
                doc[key] = [item for item in items if item != pull_val]


class InMemoryCursor:
    """Async-compatible cursor supporting sort, skip, limit, and to_list."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs

    def sort(self, key_or_list: list[tuple[str, int]]) -> "InMemoryCursor":
        for field, direction in reversed(key_or_list):
            reverse = direction != ASCENDING
            self._docs.sort(key=lambda d: d.get(field) or "", reverse=reverse)
        return self

    def skip(self, count: int) -> "InMemoryCursor":
        self._docs = self._docs[count:]
        return self

    def limit(self, count: int) -> "InMemoryCursor":
        self._docs = self._docs[:count]
        return self

    async def to_list(self, length: int | None = None) -> list[dict[str, Any]]:
        docs = self._docs[:length] if length is not None else self._docs
        return [deepcopy(d) for d in docs]


class InMemoryCollection:
    """Lightweight async MongoDB collection fake supporting Phase 2 & Phase 3 repositories."""

    def __init__(
        self,
        unique_fields: tuple[str, ...] = (),
        compound_unique: tuple[tuple[str, ...], ...] = (),
    ) -> None:
        self._docs: list[dict[str, Any]] = []
        self._unique_fields = unique_fields
        self._compound_unique = compound_unique

    async def create_indexes(self, indexes: list[Any]) -> list[str]:
        return [idx.document.get("name", "idx") for idx in indexes]

    async def insert_one(self, payload: dict[str, Any]) -> SimpleNamespace:
        doc = deepcopy(payload)
        doc.setdefault("_id", ObjectId())
        for field in self._unique_fields:
            val = doc.get(field)
            if val is not None and any(existing.get(field) == val for existing in self._docs):
                raise DuplicateKeyError(f"Duplicate value for unique field '{field}'.")
        for fields in self._compound_unique:
            if doc.get("status") == "deleting":
                continue
            key_tuple = tuple(doc.get(f) for f in fields)
            if any(part is None for part in key_tuple):
                continue
            if any(
                existing.get("status") != "deleting"
                and tuple(existing.get(f) for f in fields) == key_tuple
                for existing in self._docs
            ):
                raise DuplicateKeyError(f"Duplicate value for compound key {fields}.")
        self._docs.append(doc)
        return SimpleNamespace(inserted_id=doc["_id"])

    async def find_one(self, query: dict[str, Any]) -> dict[str, Any] | None:
        for doc in self._docs:
            if _matches_filter(doc, query):
                return deepcopy(doc)
        return None

    def find(
        self, query: dict[str, Any], projection: dict[str, int] | None = None
    ) -> InMemoryCursor:
        del projection
        matched = [deepcopy(doc) for doc in self._docs if _matches_filter(doc, query)]
        return InMemoryCursor(matched)

    async def count_documents(self, query: dict[str, Any]) -> int:
        return sum(1 for doc in self._docs if _matches_filter(doc, query))

    async def find_one_and_update(
        self,
        query: dict[str, Any],
        update: dict[str, Any],
        return_document: bool = ReturnDocument.BEFORE,
    ) -> dict[str, Any] | None:
        for idx, doc in enumerate(self._docs):
            if _matches_filter(doc, query):
                before = deepcopy(doc)
                _apply_update(doc, update)
                self._docs[idx] = doc
                return deepcopy(doc) if return_document == ReturnDocument.AFTER else before
        return None

    async def update_one(
        self,
        query: dict[str, Any],
        update: dict[str, Any],
        array_filters: list[dict[str, Any]] | None = None,
    ) -> SimpleNamespace:
        for idx, doc in enumerate(self._docs):
            if _matches_filter(doc, query):
                _apply_update(doc, update, array_filters=array_filters)
                self._docs[idx] = doc
                return SimpleNamespace(matched_count=1, modified_count=1)
        return SimpleNamespace(matched_count=0, modified_count=0)

    async def update_many(
        self,
        query: dict[str, Any],
        update: dict[str, Any],
        array_filters: list[dict[str, Any]] | None = None,
    ) -> SimpleNamespace:
        modified = 0
        for idx, doc in enumerate(self._docs):
            if _matches_filter(doc, query):
                _apply_update(doc, update, array_filters=array_filters)
                self._docs[idx] = doc
                modified += 1
        return SimpleNamespace(matched_count=modified, modified_count=modified)

    async def delete_one(self, query: dict[str, Any]) -> SimpleNamespace:
        for idx, doc in enumerate(self._docs):
            if _matches_filter(doc, query):
                self._docs.pop(idx)
                return SimpleNamespace(deleted_count=1)
        return SimpleNamespace(deleted_count=0)

    async def delete_many(self, query: dict[str, Any]) -> SimpleNamespace:
        before = len(self._docs)
        self._docs = [doc for doc in self._docs if not _matches_filter(doc, query)]
        return SimpleNamespace(deleted_count=before - len(self._docs))


class InMemoryDatabase:
    """In-memory database mapping collection names to InMemoryCollection instances."""

    def __init__(self) -> None:
        self._collections: dict[str, InMemoryCollection] = {
            "users": InMemoryCollection(unique_fields=("email_normalized",)),
            "refresh_sessions": InMemoryCollection(unique_fields=("token_hash",)),
            "collections": InMemoryCollection(),
            "documents": InMemoryCollection(
                compound_unique=(("user_id", "collection_id", "checksum_sha256"),)
            ),
            "ingestion_jobs": InMemoryCollection(),
            "conversations": InMemoryCollection(),
            "messages": InMemoryCollection(
                compound_unique=(("conversation_id", "client_message_id"),)
            ),
        }

    def __getitem__(self, name: str) -> InMemoryCollection:
        if name not in self._collections:
            self._collections[name] = InMemoryCollection()
        return self._collections[name]
