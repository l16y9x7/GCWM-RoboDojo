"""Share the exact image bytes between prompt pages in one request_log directory."""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import os
from pathlib import Path
import re
from uuid import uuid4


_TYPES = "png|jpeg|jpg|gif|webp|avif"
_DATA_PREFIX = re.compile(rf"data:image/({_TYPES});base64,")
_INLINE_IMAGE = re.compile(rf'<img src="(data:image/(?:{_TYPES});base64,[^"]*)"')
_SHARED_IMAGE = re.compile(rf'<img src="assets/([0-9a-f]{{64}})\.({_TYPES})"')
_CSP = """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src """
_INLINE_POLICY = _CSP + "data:;"
_SHARED_POLICY = _CSP + "data: 'self' file:;"


def _atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.part")
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
        if path.exists():
            temporary.chmod(path.stat().st_mode & 0o777)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def store_image(directory: Path, url: str, *, verify_existing: bool = False) -> str:
    """Return a relative source for a losslessly recoverable data URL."""
    prefix = _DATA_PREFIX.match(url)
    if prefix is None:
        return url
    encoded = url[prefix.end():]
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        return url
    if base64.b64encode(data).decode("ascii") != encoded:
        return url
    filename = hashlib.sha256(data).hexdigest() + "." + prefix[1]
    target = directory / "assets" / filename
    if not target.is_file() or (verify_existing and target.read_bytes() != data):
        target.parent.mkdir(exist_ok=True)
        _atomic_write(target, data)
    return "assets/" + filename


def export_page(source: Path, destination: Path) -> None:
    """Make one self-contained page, also accepting existing inline archives."""
    if source.resolve() == destination.resolve():
        raise ValueError("Choose an export path different from the archived page")

    def embed(match: re.Match) -> str:
        digest, subtype = match.groups()
        asset = source.parent / "assets" / f"{digest}.{subtype}"
        data = asset.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Image checksum mismatch: {asset}")
        return f'<img src="data:image/{subtype};base64,{base64.b64encode(data).decode("ascii")}"'

    page = source.read_bytes().decode("utf-8")
    page = _SHARED_IMAGE.sub(embed, page).replace(_SHARED_POLICY, _INLINE_POLICY, 1)
    _atomic_write(destination, page.encode("utf-8"))


def compact_page(source: Path) -> bool:
    """Move embedded images in an existing capture to its own shared asset directory."""
    page = source.read_bytes().decode("utf-8")
    if _INLINE_POLICY not in page and _SHARED_POLICY not in page:
        return False
    changed = False

    def share(match: re.Match) -> str:
        nonlocal changed
        src = store_image(source.parent, match[1], verify_existing=True)
        changed |= src != match[1]
        return f'<img src="{src}"'

    compact = _INLINE_IMAGE.sub(share, page)
    if changed:
        compact = compact.replace(_INLINE_POLICY, _SHARED_POLICY, 1)
        _atomic_write(source, compact.encode("utf-8"))
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="export one standalone HTML page")
    export.add_argument("page", type=Path)
    export.add_argument("destination", type=Path)
    compact = commands.add_parser("compact", help="compact archived call_*.html pages in place")
    compact.add_argument("path", type=Path, help="a captured page, request_log directory, or batch directory")
    args = parser.parse_args()
    if args.command == "export":
        export_page(args.page, args.destination)
        print(args.destination)
    else:
        if not args.path.exists():
            parser.error(f"Path does not exist: {args.path}")
        pages = args.path.rglob("call_*.html") if args.path.is_dir() else [args.path]
        count = sum(compact_page(p) for p in pages if re.fullmatch(r"call_[0-9]+\.html", p.name))
        print(f"Compacted {count} prompt pages")


if __name__ == "__main__":
    main()
