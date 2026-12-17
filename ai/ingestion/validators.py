"""File validation, filename sanitization, SHA-256 hashing, and archive safety checks."""

import hashlib
import io
from pathlib import Path
import re
import zipfile
from typing import Set

from ai.ingestion.models import ValidationResult

ALLOWED_EXTENSIONS: Set[str] = {".pdf", ".docx", ".txt", ".md", ".markdown"}
DEFAULT_MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
DEFAULT_MAX_BATCH_SIZE = 20

# DOCX (ZIP) archive bomb protection limits
MAX_DOCX_ENTRIES = 1000
MAX_DOCX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024  # 100 MB
MAX_DOCX_COMPRESSION_RATIO = 100.0


def normalize_file_type(extension: str) -> str:
    """Normalize supported extensions into canonical file_type labels."""
    ext = extension.lower()
    if ext in {".md", ".markdown"}:
        return "markdown"
    return ext.lstrip(".")


def inspect_and_sanitize_filename(raw_filename: str) -> str:
    """
    Validate against path traversal and return a safe display filename.

    Raises ValueError if explicit traversal markers, directory separators,
    drive prefixes, or NUL bytes are detected.
    """
    if not raw_filename or not raw_filename.strip():
        raise ValueError("Filename cannot be empty.")

    if "\x00" in raw_filename:
        raise ValueError("Unsafe filename: NUL byte detected.")

    # Reject explicit path traversal or directory components
    if (
        "/" in raw_filename
        or "\\" in raw_filename
        or ".." in raw_filename
        or re.match(r"^[A-Za-z]:", raw_filename)
    ):
        raise ValueError(
            "Unsafe filename: path separators, drive prefixes, or '..' traversal sequences are not allowed."
        )

    candidate = raw_filename.strip()
    path_obj = Path(candidate)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", path_obj.stem).strip("._")
    if not stem:
        stem = "document"
    ext = path_obj.suffix.lower()
    safe_name = f"{stem}{ext}"
    return safe_name[:180]


def validate_docx_archive_safety(content: bytes) -> None:
    """
    Verify DOCX is a valid ZIP container with safe expansion limits
    and required word/document.xml entry.
    """
    if not content.startswith(b"PK\x03\x04"):
        raise ValueError("Corrupted or invalid DOCX file: missing ZIP signature.")

    try:
        with zipfile.ZipFile(io.BytesIO(content), "r") as zf:
            infos = zf.infolist()
            if len(infos) > MAX_DOCX_ENTRIES:
                raise ValueError(
                    f"DOCX archive exceeds maximum entry limit ({MAX_DOCX_ENTRIES})."
                )

            total_uncompressed = 0
            names = set()
            for info in infos:
                if ".." in info.filename or info.filename.startswith(("/", "\\")):
                    raise ValueError("Unsafe archive entry path inside DOCX.")
                total_uncompressed += info.file_size
                if total_uncompressed > MAX_DOCX_UNCOMPRESSED_BYTES:
                    raise ValueError(
                        "DOCX archive exceeds safe uncompressed size limit (100 MB)."
                    )
                if info.compress_size > 0:
                    ratio = info.file_size / info.compress_size
                    if ratio > MAX_DOCX_COMPRESSION_RATIO and info.file_size > 1024 * 1024:
                        raise ValueError(
                            "DOCX archive rejected due to suspicious compression ratio."
                        )
                names.add(info.filename)

            if "word/document.xml" not in names:
                raise ValueError(
                    "Invalid DOCX structure: missing 'word/document.xml'."
                )
    except zipfile.BadZipFile as exc:
        raise ValueError("Corrupted DOCX archive: cannot open ZIP structure.") from exc


def validate_document_bytes(
    filename: str,
    content: bytes,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
) -> ValidationResult:
    """
    Validate filename safety, extension, file size, content magic bytes,
    and compute SHA-256 hash.
    """
    sha256 = hashlib.sha256(content).hexdigest() if content else ""
    size = len(content)

    try:
        safe_name = inspect_and_sanitize_filename(filename)
    except ValueError as exc:
        return ValidationResult(
            is_valid=False,
            sanitized_filename="unsafe_filename",
            file_type="unknown",
            file_size_bytes=size,
            sha256=sha256,
            error_code="UNSAFE_FILENAME",
            error_message=str(exc),
        )

    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return ValidationResult(
            is_valid=False,
            sanitized_filename=safe_name,
            file_type=ext.lstrip(".") or "unknown",
            file_size_bytes=size,
            sha256=sha256,
            error_code="UNSUPPORTED_FILE_TYPE",
            error_message=(
                f"Unsupported file type '{ext or 'none'}'. "
                f"Allowed formats: PDF, DOCX, TXT, Markdown."
            ),
        )

    file_type = normalize_file_type(ext)

    if size == 0:
        return ValidationResult(
            is_valid=False,
            sanitized_filename=safe_name,
            file_type=file_type,
            file_size_bytes=0,
            sha256=sha256,
            error_code="EMPTY_FILE",
            error_message=f"File '{safe_name}' is empty (0 bytes).",
        )

    if size > max_file_size_bytes:
        max_mb = round(max_file_size_bytes / (1024 * 1024), 2)
        return ValidationResult(
            is_valid=False,
            sanitized_filename=safe_name,
            file_type=file_type,
            file_size_bytes=size,
            sha256=sha256,
            error_code="FILE_TOO_LARGE",
            error_message=(
                f"File '{safe_name}' ({size} bytes) exceeds maximum allowed size of {max_mb} MB."
            ),
        )

    # Format-specific magic-byte / structural checks
    if file_type == "pdf":
        if b"%PDF-" not in content[:1024]:
            return ValidationResult(
                is_valid=False,
                sanitized_filename=safe_name,
                file_type=file_type,
                file_size_bytes=size,
                sha256=sha256,
                error_code="CORRUPTED_FILE",
                error_message=f"File '{safe_name}' does not have a valid %PDF header.",
            )
    elif file_type == "docx":
        try:
            validate_docx_archive_safety(content)
        except ValueError as exc:
            return ValidationResult(
                is_valid=False,
                sanitized_filename=safe_name,
                file_type=file_type,
                file_size_bytes=size,
                sha256=sha256,
                error_code="CORRUPTED_FILE",
                error_message=str(exc),
            )
    elif file_type in {"txt", "markdown"}:
        if b"\x00" in content:
            return ValidationResult(
                is_valid=False,
                sanitized_filename=safe_name,
                file_type=file_type,
                file_size_bytes=size,
                sha256=sha256,
                error_code="CORRUPTED_FILE",
                error_message=f"File '{safe_name}' contains binary NUL bytes and is not valid text.",
            )

    return ValidationResult(
        is_valid=True,
        sanitized_filename=safe_name,
        file_type=file_type,
        file_size_bytes=size,
        sha256=sha256,
    )

