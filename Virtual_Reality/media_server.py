import argparse
import json
import mimetypes
import os
import random
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
from typing import Optional

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".avif"}
VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov", ".m4v", ".avi"}
MEDIA_EXTS = IMAGE_EXTS | VIDEO_EXTS

# Ensure modern media MIME types are always registered on Windows
mimetypes.init()
for ext, mime in {
    ".webp": "image/webp",
    ".avif": "image/avif",
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
}.items():
    mimetypes.add_type(mime, ext)

RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)$")


class MediaLibrary:
    def __init__(self, root_dir: Path, folders: list[str], order: str = "bag"):
        self.root_dir = root_dir.resolve()
        self.folders = folders
        self.order = order
        self._lock = threading.Lock()
        self.indexed_files: set[str] = set()
        self.items: list[dict[str, str]] = []
        self._deck: list[dict[str, str]] = []
        self.image_count = 0
        self.video_count = 0
        self.rescan()

    def rescan(self) -> int:
        found: list[dict[str, str]] = []
        search_roots: list[Path] = []

        for folder in self.folders:
            #candidate = (self.root_dir / folder).resolve()
            candidate = self.root_dir / folder   # ALLOW SYMLINKED FOLDER >> remove .resolve() here
            if candidate.is_dir():
                search_roots.append(candidate)

        if not search_roots:
            search_roots = [self.root_dir]

        seen_paths: set[str] = set()
        img_n = 0
        vid_n = 0

        for scan_root in search_roots:
            for dirpath, dirnames, filenames in os.walk(scan_root, followlinks=True):
                dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
                for fname in sorted(filenames):
                    if fname.startswith("."):
                        continue
                    ext = Path(fname).suffix.lower()
                    if ext not in MEDIA_EXTS:
                        continue
                    full_path = Path(dirpath) / fname
                    try:
                        rel_posix = full_path.relative_to(self.root_dir).as_posix()
                    except ValueError:
                        continue
                    if rel_posix in seen_paths:
                        continue
                    seen_paths.add(rel_posix)
                    mtype = "image" if ext in IMAGE_EXTS else "video"
                    if mtype == "image":
                        img_n += 1
                    else:
                        vid_n += 1
                    found.append({"filename": rel_posix, "type": mtype})

        with self._lock:
            self.items = found
            self.image_count = img_n
            self.video_count = vid_n
            self._deck = list(found)
            if self.order in ("bag", "random"):
                random.shuffle(self._deck)
            self.indexed_files = seen_paths
            return len(self.items)

    def is_indexed(self, rel_posix: str) -> bool:
        with self._lock:
            return rel_posix in self.indexed_files

    def next_chunk(self, limit: int) -> list[dict[str, str]]:
        limit = max(1, min(limit, 500))
        with self._lock:
            if not self.items:
                return []

            if self.order == "random":
                return [random.choice(self.items) for _ in range(limit)]

            if self.order == "sequential":
                out = []
                for _ in range(limit):
                    if not self._deck:
                        self._deck = list(self.items)
                    out.append(self._deck.pop(0))
                return out

            # Default "bag": non-repeating shuffled deck that reshuffles cleanly per full pass
            out = []
            while len(out) < limit:
                if not self._deck:
                    self._deck = list(self.items)
                    random.shuffle(self._deck)
                out.append(self._deck.pop())
            return out

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "total_files": len(self.items),
                "images": self.image_count,
                "videos": self.video_count,
            }


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class MediaHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def library(self) -> MediaLibrary:
        return self.server.library  # type: ignore[attr-defined]

    @property
    def root_dir(self) -> Path:
        return self.server.root_dir  # type: ignore[attr-defined]

    @property
    def html_path(self) -> Path:
        return self.server.html_path  # type: ignore[attr-defined]

    def log_message(self, format: str, *args) -> None:
        # Suppress noisy per-asset GET logs while keeping errors visible
        return

    def _send_json(self, payload, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, file_path: Path, send_body: bool = True, no_store: bool = False) -> None:
        if not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return

        file_size = file_path.stat().st_size
        ctype, _ = mimetypes.guess_type(str(file_path))
        if not ctype:
            ctype = "application/octet-stream"

        range_header = self.headers.get("Range")
        start = 0
        end = file_size - 1
        is_partial = False

        if range_header and file_size > 0:
            match = RANGE_RE.match(range_header.strip())
            if match:
                s_str, e_str = match.groups()
                if s_str == "" and e_str != "":
                    suffix_len = int(e_str)
                    start = max(0, file_size - suffix_len)
                    end = file_size - 1
                elif s_str != "":
                    start = int(s_str)
                    end = int(e_str) if e_str != "" else file_size - 1
                    end = min(end, file_size - 1)
                if start > end or start >= file_size:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                is_partial = True

        content_length = max(0, (end - start + 1) if file_size > 0 else 0)
        self.send_response(HTTPStatus.PARTIAL_CONTENT if is_partial else HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(content_length))
        if is_partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header(
            "Cache-Control",
            "no-store" if no_store else "public, max-age=3600",
        )
        self.end_headers()

        if not send_body or content_length == 0:
            return

        chunk_size = 256 * 1024
        remaining = content_length
        with file_path.open("rb") as f:
            f.seek(start)
            while remaining > 0:
                data = f.read(min(chunk_size, remaining))
                if not data:
                    break
                self.wfile.write(data)
                remaining -= len(data)

    def _resolve_safe_path(self, url_path: str) -> Optional[Path]:
        rel = unquote(url_path).lstrip("/")
        if not rel or rel in ("index.html", "ai_studio_code.html"):
            return self.html_path
        if ".." in Path(rel).parts:
            return None

        raw_candidate = self.root_dir / rel
        resolved = raw_candidate.resolve()
        try:
            resolved.relative_to(self.root_dir)
            return resolved
        except ValueError:
            # Allow symlinks/junctions only if they point to an indexed media file
            if self.library.is_indexed(rel):
                return raw_candidate
            return None

    def do_HEAD(self) -> None:
        self._handle_request(send_body=False)

    def do_GET(self) -> None:
        self._handle_request(send_body=True)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/refresh":
            total = self.library.rescan()
            stats = self.library.stats()
            self._send_json({"status": "Folders rescanned successfully!", **stats, "total_files": total})
        else:
            self.send_error(HTTPStatus.METHOD_NOT_ALLOWED)

    def _handle_request(self, send_body: bool) -> None:
        try:
            parsed = urlparse(self.path)
            if parsed.path == "/api/media":
                query = parse_qs(parsed.query)
                try:
                    limit = int(query.get("limit", ["50"])[0])
                except ValueError:
                    limit = 50
                self._send_json(self.library.next_chunk(limit))
                return

            if parsed.path == "/api/refresh":
                self.library.rescan()
                self._send_json({"status": "Folders rescanned successfully!", **self.library.stats()})
                return

            if parsed.path == "/api/stats":
                self._send_json(self.library.stats())
                return

            target = self._resolve_safe_path(parsed.path)
            if target is None:
                self.send_error(HTTPStatus.FORBIDDEN, "Access denied")
                return

            is_html = target == self.html_path or target.suffix.lower() == ".html"
            self._serve_file(target, send_body=send_body, no_store=is_html)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # Normal when Chromium aborts partial video requests during fast scrolling
            self.close_connection = True

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Hands-free local media server for VR 3D feed")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--root", default=".", help="Media root directory (default: current folder)")
    parser.add_argument(
        "--folders",
        nargs="+",
        default=["video", "image"],
        help="Subfolders under --root to scan recursively (falls back to --root if missing)",
    )
    parser.add_argument(
        "--order",
        choices=["bag", "random", "sequential"],
        default="bag",
        help="bag = shuffled without repeats until full pass; random = with replacement",
    )
    args = parser.parse_args()

    root_dir = Path(args.root).resolve()
    html_path = root_dir / "ai_studio_code.html"
    if not html_path.is_file():
        script_html = Path(__file__).resolve().parent / "ai_studio_code.html"
        if script_html.is_file():
            html_path = script_html
        elif (root_dir / "index.html").is_file():
            html_path = root_dir / "index.html"

    library = MediaLibrary(root_dir=root_dir, folders=args.folders, order=args.order)
    stats = library.stats()

    server = ReusableThreadingHTTPServer((args.host, args.port), MediaHandler)
    server.library = library  # type: ignore[attr-defined]
    server.root_dir = root_dir  # type: ignore[attr-defined]
    server.html_path = html_path  # type: ignore[attr-defined]

    print(f"Serving media feed at http://{args.host}:{args.port}/")
    print(f"Root: {root_dir} | HTML: {html_path.name}")
    print(f"Indexed {stats['total_files']} files ({stats['images']} images, {stats['videos']} videos) [order={args.order}]")
    if stats["total_files"] == 0:
        print("Warning: No supported media files found. Add files under 'video/' or 'image/' and click Rescan.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down media server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
