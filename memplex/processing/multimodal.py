"""Native screenshot & multimodal visual indexing and retrieval helpers (Gap 2).

Moves Memplex beyond caller-supplied ``source.vision`` dicts by providing:

1. **Zero-dependency native image header inspection** (PNG / JPEG / GIF / WebP
   dimensions, format, byte size, aspect ratio) using stdlib ``struct`` so local
   screenshots are validated and indexed even when Pillow / Tesseract / VLMs are
   absent.
2. **Safe screenshot path resolution** (fail-closed against path traversal
   outside ``screenshot_root`` / ``MEMPLEX_SCREENSHOT_ROOT``).
3. **Automatic write-time visual cue extraction**: runs any registered Vision LLM
   provider on ``ImageExtractor``, local OCR (``ImageExtractor``), and native
   header/anchor metadata extraction to attach searchable visual cues +
   ``screenshot_refs`` to memory nodes.
4. **First-class retrieval attachment resolution**: surfaces ``visual_refs`` from
   :class:`~memplex.models.SearchResult` hits and optionally packs base64 image
   blocks for multimodal answerers.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SCREENSHOT_INLINE_RE = re.compile(
    r"(?:^|(?<=[\s\[|]))(?:screenshot|screen_path|image)\s*[:=]\s*([^\s\]|,;\"']{2,260})",
    re.IGNORECASE,
)
_MEDIA_TYPE_BY_EXT: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
_MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MiB safety ceiling


@dataclass(frozen=True, slots=True)
class ImageHeaderInfo:
    """Zero-dependency native metadata parsed from an image file header."""

    format: str
    width: int
    height: int
    byte_size: int

    @property
    def aspect_label(self) -> str:
        if self.width <= 0 or self.height <= 0:
            return "unknown"
        ratio = self.width / self.height
        if ratio >= 1.25:
            return "landscape"
        if ratio <= 0.8:
            return "portrait"
        return "square"

    def to_cue(self) -> str:
        if self.width > 0 and self.height > 0:
            return f"screen={self.format} {self.width}x{self.height} ({self.aspect_label})"
        return f"screen={self.format} ({self.byte_size}B)"


_JPEG_SOF_MARKERS = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)


def _parse_jpeg_dimensions(data: bytes) -> tuple[int, int]:
    idx = 2
    n = len(data)
    while idx + 4 < n:
        if data[idx] != 0xFF:
            idx += 1
            continue
        while idx < n and data[idx] == 0xFF:
            idx += 1
        if idx >= n:
            break
        marker = data[idx]
        idx += 1
        if marker in {0xD8, 0x01} or 0xD0 <= marker <= 0xD7:
            continue
        if marker in {0xD9, 0xDA}:  # EOI or SOS (entropy-coded scan data follows)
            break
        if idx + 2 > n:
            break
        seg_len = struct.unpack(">H", data[idx : idx + 2])[0]
        if seg_len < 2 or idx + seg_len > n:
            break
        if marker in _JPEG_SOF_MARKERS and seg_len >= 7:
            height, width = struct.unpack(">HH", data[idx + 3 : idx + 7])
            return int(width), int(height)
        idx += seg_len
    return 0, 0


def _parse_webp_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 30 or data[0:4] != b"RIFF" or data[8:12] != b"WEBP":
        return 0, 0
    chunk_type = data[12:16]
    if chunk_type == b"VP8X":
        width = 1 + int.from_bytes(data[24:27], "little")
        height = 1 + int.from_bytes(data[27:30], "little")
        return width, height
    if chunk_type == b"VP8L" and len(data) >= 25 and data[20] == 0x2F:
        bits = struct.unpack("<I", data[21:25])[0]
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if chunk_type == b"VP8 " and len(data) >= 30 and data[23:26] == b"\x9d\x01\x2a":
        width, height = struct.unpack("<HH", data[26:30])
        return width & 0x3FFF, height & 0x3FFF
    return 0, 0


def inspect_image_header(path: str | Path) -> ImageHeaderInfo | None:
    """Parse format and pixel dimensions from PNG/JPEG/GIF/WebP bytes without Pillow."""
    file_path = Path(path)
    try:
        size = int(file_path.stat().st_size)
        if size <= 0 or size > _MAX_IMAGE_BYTES:
            return None
        with file_path.open("rb") as fh:
            head = fh.read(65_536)
    except OSError:
        return None

    if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        width, height = struct.unpack(">II", head[16:24])
        return ImageHeaderInfo("png", int(width), int(height), size)
    if len(head) >= 10 and head[:6] in {b"GIF87a", b"GIF89a"}:
        width, height = struct.unpack("<HH", head[6:10])
        return ImageHeaderInfo("gif", int(width), int(height), size)
    if len(head) >= 4 and head[:2] == b"\xff\xd8":
        width, height = _parse_jpeg_dimensions(head)
        return ImageHeaderInfo("jpeg", width, height, size)
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        width, height = _parse_webp_dimensions(head)
        return ImageHeaderInfo("webp", width, height, size)
    return None


def _is_within_root(candidate: Path, root: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _resolved_image_file(candidate: Path, *, root: Path | None = None) -> Path | None:
    """Resolve *candidate* to an existing allowed image file (confined to *root* when given)."""
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    if root is not None and not _is_within_root(resolved, root):
        return None
    if candidate.suffix.lower() not in _MEDIA_TYPE_BY_EXT:
        return None
    if resolved.suffix.lower() not in _MEDIA_TYPE_BY_EXT:
        return None
    return resolved if resolved.is_file() else None


def resolve_screenshot_path(
    ref: str,
    *,
    screenshot_root: str | Path | None = None,
) -> Path | None:
    """Resolve a screenshot reference safely, failing closed against traversal & non-image files."""
    cleaned = (ref or "").strip()
    if not cleaned or "\x00" in cleaned:
        return None
    if cleaned.startswith(("http://", "https://", "data:")):
        return None

    raw_root = screenshot_root or os.environ.get("MEMPLEX_SCREENSHOT_ROOT", "").strip()
    if raw_root:
        root_path = Path(raw_root).expanduser()
        if not root_path.is_dir():
            return None
        ref_path = Path(cleaned)
        if ref_path.is_absolute():
            return _resolved_image_file(ref_path, root=root_path)
        parts = ref_path.parts
        if ".." in parts:
            return None
        candidates = [root_path / ref_path]
        if len(parts) > 1 and parts[0].lower() in {"screenshots", "screens", "web_screens"}:
            candidates.append(root_path / Path(*parts[1:]))
        for candidate in candidates:
            resolved = _resolved_image_file(candidate, root=root_path)
            if resolved is not None:
                return resolved
        return None

    # Without a configured root, only allow explicit absolute existing image files
    # without parent-traversal segments (and enforce image extension after symlink resolution).
    ref_path = Path(cleaned).expanduser()
    if ".." in ref_path.parts or not ref_path.is_absolute():
        return None
    return _resolved_image_file(ref_path)


def _cues_from_vision_dict(vision: dict[str, Any]) -> list[str]:
    cues: list[str] = []
    if vision.get("page_type"):
        cues.append(f"page_type={vision['page_type']}")
    if vision.get("layout"):
        cues.append(f"layout={vision['layout']}")
    if vision.get("summary"):
        cues.append(f"visual={str(vision['summary'])[:220]}")
    for comp in vision.get("components") or ():
        if not isinstance(comp, dict):
            continue
        label = str(comp.get("label") or comp.get("function") or "").strip()
        ctype = str(comp.get("type") or "").strip()
        data = comp.get("data")
        if label:
            entry = f"{ctype}:{label}" if ctype else label
            if data:
                entry = f"{entry} ({data})"
            cues.append(entry[:160])
    return cues


def extract_screenshot_visual_cues(
    screenshot_ref: str,
    *,
    image_extractor: Any | None = None,
    screenshot_root: str | Path | None = None,
    location: str = "",
) -> tuple[str, ...]:
    """Extract searchable multimodal cues from a local screenshot artifact.

    Combines (in priority order, all fail-soft):
    1. Registered Vision LLM provider on *image_extractor* (``extract_with_vision``)
    2. Local OCR via *image_extractor* (``extract``)
    3. Native zero-dependency image header inspection (format, resolution, aspect)
    """
    resolved = resolve_screenshot_path(screenshot_ref, screenshot_root=screenshot_root)
    if resolved is None:
        return ()

    cues: list[str] = []
    if image_extractor is not None:
        has_vision = bool(getattr(image_extractor, "has_vision", False))
        if has_vision:
            extract_vision = getattr(image_extractor, "extract_with_vision", None)
            if callable(extract_vision):
                try:
                    vision_prompt = (
                        f"Describe visible UI elements, text, numbers, alerts, and state on screen"
                        f"{f' at {location}' if location else ''}."
                    )
                    vision_data = extract_vision(str(resolved), prompt=vision_prompt)
                    if isinstance(vision_data, dict):
                        cues.extend(_cues_from_vision_dict(vision_data))
                except Exception as exc:  # noqa: BLE001 - vision failure degrades cleanly
                    logger.debug("native screenshot vision failed for %s: %s", resolved, exc)

        has_ocr = bool(getattr(image_extractor, "has_ocr", False))
        if has_ocr:
            extract_ocr = getattr(image_extractor, "extract", None)
            if callable(extract_ocr):
                try:
                    ocr_text = extract_ocr(str(resolved))
                    if isinstance(ocr_text, str) and ocr_text.strip():
                        compact = re.sub(r"\s+", " ", ocr_text).strip()[:260]
                        cues.append(f"ocr={compact}")
                except Exception as exc:  # noqa: BLE001 - OCR failure degrades cleanly
                    logger.debug("native screenshot OCR failed for %s: %s", resolved, exc)

    header = inspect_image_header(resolved)
    if header is not None:
        cues.append(header.to_cue())

    return tuple(dict.fromkeys(c for c in cues if c))[:6]


def parse_screenshot_refs_from_text(text: str) -> list[str]:
    """Extract ordered, deduplicated screenshot references from summary or namespace strings."""
    refs: list[str] = []
    for match in _SCREENSHOT_INLINE_RE.finditer(text or ""):
        ref = match.group(1).strip()
        if ref and ref not in refs:
            refs.append(ref)
    return refs


def parse_namespace_screenshot_refs(namespace: Any) -> list[str]:
    """Extract ordered screenshot refs from a node's ``namespace['screenshot_refs']`` field."""
    if not isinstance(namespace, dict):
        return []
    raw = namespace.get("screenshot_refs")
    if isinstance(raw, str) and raw.strip():
        return [part.strip() for part in raw.split(";") if part.strip()]
    if isinstance(raw, (list, tuple)):
        return [str(part).strip() for part in raw if str(part).strip()]
    return []


def load_image_base64(
    path: Path,
    *,
    max_edge: int = 1024,
) -> tuple[str, str] | None:
    """Encode a validated local image file as ``(media_type, base64_data)``."""
    try:
        if path.stat().st_size > _MAX_IMAGE_BYTES:
            return None
        raw = path.read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(raw)).convert("RGB")
        img.thumbnail((max_edge, max_edge))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        return ("image/jpeg", base64.b64encode(buf.getvalue()).decode("ascii"))
    except Exception:  # noqa: BLE001 - stdlib fallback when Pillow absent or format special
        media = _MEDIA_TYPE_BY_EXT.get(path.suffix.lower(), "image/png")
        return (media, base64.b64encode(raw).decode("ascii"))


def retrieved_image_budget(question: str, max_images: int) -> int:
    """Optional text-first policy for a question with explicit lettered alternatives.

    Only the budget for additional historical images is affected. Always
    send the user's question attachments separately. Callers can retain a
    fixed budget for tasks that require comparing images.
    """
    if type(max_images) is not int or max_images < 0:
        raise ValueError("max_images must be a nonnegative integer")
    choices = set(re.findall(r"(?m)^[ \t]*\(?([A-H])[).:][ \t]+", question))
    return 0 if {"A", "B"} <= choices else max_images


def resolve_visual_attachments(
    results: list[Any],
    *,
    max_images: int = 6,
    screenshot_root: str | Path | None = None,
    include_base64: bool = False,
) -> list[dict[str, Any]]:
    """Resolve ranked, deduplicated multimodal visual attachments from SearchResult hits."""
    limit = max(0, int(max_images))
    if limit == 0 or not results:
        return []
    attachments: list[dict[str, Any]] = []
    seen_refs: set[str] = set()
    seen_resolved: set[Path] = set()
    for hit in results:
        raw_refs: list[str] = []
        hit_refs = getattr(hit, "visual_refs", None)
        if isinstance(hit_refs, (list, tuple)):
            raw_refs.extend(str(r).strip() for r in hit_refs if str(r).strip())
        summary = getattr(hit, "summary", "") or ""
        raw_refs.extend(parse_screenshot_refs_from_text(summary))
        for ref in raw_refs:
            if ref in seen_refs:
                continue
            seen_refs.add(ref)
            resolved = resolve_screenshot_path(ref, screenshot_root=screenshot_root)
            if resolved is not None:
                if resolved in seen_resolved:
                    continue
                seen_resolved.add(resolved)
            entry: dict[str, Any] = {
                "ref": ref,
                "source_id": str(getattr(hit, "func_id", "") or ""),
                "resolved_path": str(resolved) if resolved is not None else None,
                "exists": resolved is not None,
            }
            if resolved is not None:
                header = inspect_image_header(resolved)
                if header is not None:
                    entry["format"] = header.format
                    entry["width"] = header.width
                    entry["height"] = header.height
                if include_base64:
                    packed = load_image_base64(resolved)
                    if packed is not None:
                        entry["media_type"], entry["base64"] = packed
            attachments.append(entry)
            if len(attachments) >= limit:
                return attachments
    return attachments
