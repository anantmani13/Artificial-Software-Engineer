"""Persistent object storage (Supabase Storage) for generated apps up to 100 MB+.

All cloud-storage code lives in this single file so you can swap to S3, Cloudflare R2,
or GCS later without touching any agent or UI code.
When SUPABASE_URL / SUPABASE_SERVICE_KEY are not set, everything falls back cleanly to local disk.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import (
    get_supabase_bucket,
    get_supabase_service_key,
    get_supabase_url,
)


def is_cloud_storage_configured() -> bool:
    return bool(get_supabase_url() and get_supabase_service_key())


def _get_client() -> Any:
    try:
        from supabase import create_client
    except ImportError as exc:
        raise RuntimeError("supabase package not installed. Run: pip install supabase") from exc
    return create_client(get_supabase_url(), get_supabase_service_key())


def upload_app_artifact(
    user_id: str,
    thread_id: str,
    local_path: Path,
    content_type: str = "text/html",
) -> str:
    """Upload a generated file (HTML, screenshot, ZIP up to 100 MB) and return its public/signed URL.

    Returns empty string if cloud storage is not configured or upload fails.
    """
    if not is_cloud_storage_configured() or not local_path.exists():
        return ""

    bucket = get_supabase_bucket()
    safe_user = (user_id or "anonymous").replace("@", "_at_").replace("/", "_")
    remote_path = f"{safe_user}/{thread_id}/{local_path.name}"

    try:
        client = _get_client()
        data = local_path.read_bytes()
        client.storage.from_(bucket).upload(
            path=remote_path,
            file=data,
            file_options={"content-type": content_type, "upsert": "true"},
        )
        return str(client.storage.from_(bucket).get_public_url(remote_path))
    except Exception:
        return ""


def get_supabase_storage_url(user_id: str, thread_id: str, filename: str) -> str:
    """Return public URL for an already-uploaded artifact in Supabase Storage."""
    if not is_cloud_storage_configured():
        return ""
    bucket = get_supabase_bucket()
    safe_user = (user_id or "anonymous").replace("@", "_at_").replace("/", "_")
    remote_path = f"{safe_user}/{thread_id}/{filename}"
    try:
        client = _get_client()
        return str(client.storage.from_(bucket).get_public_url(remote_path))
    except Exception:
        return ""


def download_app_artifact(user_id: str, thread_id: str, filename: str) -> bytes | None:
    """Download a saved artifact (e.g. index.html) from Supabase Storage."""
    if not is_cloud_storage_configured():
        return None
    bucket = get_supabase_bucket()
    safe_user = (user_id or "anonymous").replace("@", "_at_").replace("/", "_")
    remote_path = f"{safe_user}/{thread_id}/{filename}"
    try:
        data = _get_client().storage.from_(bucket).download(remote_path)
        return bytes(data) if data else None
    except Exception:
        return None


def make_chainlit_storage_client() -> Any:
    """Return a Chainlit BaseStorageClient backed by Supabase Storage (for persistent chat elements)."""
    if not is_cloud_storage_configured():
        return None

    from chainlit.data.storage_clients.base import BaseStorageClient

    class SupabaseChainlitStorageClient(BaseStorageClient):
        def __init__(self) -> None:
            self.bucket = get_supabase_bucket()

        async def upload_file(
            self,
            object_key: str,
            data: bytes | str,
            mime: str = "application/octet-stream",
            overwrite: bool = True,
            content_disposition: str | None = None,
        ) -> dict[str, Any]:
            raw = data.encode("utf-8") if isinstance(data, str) else data
            client = _get_client()
            client.storage.from_(self.bucket).upload(
                path=object_key,
                file=raw,
                file_options={
                    "content-type": mime or "application/octet-stream",
                    "upsert": "true" if overwrite else "false",
                },
            )
            url = str(client.storage.from_(self.bucket).get_public_url(object_key))
            return {"object_key": object_key, "url": url}

        async def delete_file(self, object_key: str) -> bool:
            try:
                _get_client().storage.from_(self.bucket).remove([object_key])
                return True
            except Exception:
                return False

        async def get_read_url(self, object_key: str) -> str:
            return str(_get_client().storage.from_(self.bucket).get_public_url(object_key))

        async def close(self) -> None:
            return None

    return SupabaseChainlitStorageClient()
