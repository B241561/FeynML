"""
Safe ingestion of an uploaded project .zip.

The archive is hostile input. Nothing in it is ever imported, executed or
unpickled. Entries are validated and written one at a time (extractall is not
used), and only regular files are ever created.

    with ingest_zip(path) as result:
        if result.ok:
            ...read files under result.root...
    # the temporary directory is gone here, even if the body raised

Hostile content (traversal, absolute paths, links, bombs, blown limits)
rejects the whole archive. Ordinary unwanted files are skipped with a reason.
"""

import os
import re
import stat
import tempfile
import zipfile
import zlib
from contextlib import contextmanager
from dataclasses import dataclass, field

MAX_ZIP_BYTES = 50 * 1024 * 1024
MAX_TOTAL_BYTES = 100 * 1024 * 1024
MAX_FILE_COUNT = 2000            # files actually kept
MAX_ENTRY_COUNT = 20000          # entries listed in the archive, skipped included
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_DATA_FILE_BYTES = 256 * 1024
MAX_COMPRESSION_RATIO = 100
RATIO_CHECK_MIN_BYTES = 1024 * 1024   # tiny repetitive files are harmless
_CHUNK = 64 * 1024

SKIP_DIRS = {'.git', 'node_modules', 'venv', '.venv', '__pycache__'}
MODEL_SUFFIXES = ('.pkl', '.pickle', '.joblib', '.pt', '.pth', '.h5', '.onnx')
IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tif', '.tiff', '.webp', '.ico')
ARCHIVE_SUFFIXES = ('.zip', '.tar', '.gz', '.tgz', '.bz2', '.xz', '.7z', '.rar',
                    '.whl', '.jar', '.egg')
SECRET_SUFFIXES = ('.pem', '.key', '.pfx', '.p12')
DATA_SUFFIXES = ('.csv', '.tsv', '.json', '.jsonl', '.parquet', '.feather',
                 '.npy', '.npz', '.xlsx', '.db', '.sqlite')
WINDOWS_RESERVED = re.compile(r'^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$', re.I)


class UnsafeArchive(Exception):
    """The archive as a whole is rejected."""


@dataclass
class IngestResult:
    root: str
    kept: list = field(default_factory=list)      # relative paths, '/' separated
    skipped: list = field(default_factory=list)   # {'path', 'reason'}
    errors: list = field(default_factory=list)    # why the archive was rejected

    @property
    def ok(self):
        return not self.errors


@contextmanager
def ingest_zip(zip_path):
    """Extract a project zip into a fresh temp directory that is always removed."""
    with tempfile.TemporaryDirectory(prefix='feynml_ingest_') as root:
        result = IngestResult(root=root)
        try:
            _extract(zip_path, result)
        except UnsafeArchive as exc:
            result.errors.append(str(exc))
        except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError) as exc:
            result.errors.append(f'Not a readable zip file: {exc}')
        except OSError as exc:
            result.errors.append(f'Could not read the archive: {exc.strerror or exc}')
        if result.errors:
            result.kept.clear()      # nothing from a rejected archive is usable
        yield result


def _extract(zip_path, result):
    if os.path.getsize(zip_path) > MAX_ZIP_BYTES:
        raise UnsafeArchive(f'Zip file is larger than {MAX_ZIP_BYTES} bytes')

    with zipfile.ZipFile(zip_path) as archive:
        entries = archive.infolist()
        if len(entries) > MAX_ENTRY_COUNT:
            raise UnsafeArchive(f'Too many entries in the archive ({len(entries)})')

        # Validate every entry before writing anything.
        checked = [(info, _safe_parts(info)) for info in entries]

        seen, total = set(), 0
        for info, parts in checked:
            if info.is_dir():
                continue
            name = '/'.join(parts)
            reason = _skip_reason(info, parts)
            if not reason and name.lower() in seen:
                reason = 'duplicate file name'
            if reason:
                result.skipped.append({'path': name, 'reason': reason})
                continue
            seen.add(name.lower())

            if len(result.kept) >= MAX_FILE_COUNT:
                raise UnsafeArchive(f'More than {MAX_FILE_COUNT} files')
            if (info.file_size > RATIO_CHECK_MIN_BYTES
                    and info.file_size > MAX_COMPRESSION_RATIO * max(info.compress_size, 1)):
                raise UnsafeArchive(f'Suspicious compression ratio (zip bomb): {name}')

            written = _write_entry(archive, info, result.root, parts, total)
            if written is None:
                result.skipped.append({'path': name, 'reason': 'path conflicts with another entry'})
                continue
            total += written
            result.kept.append(name)


def _safe_parts(info):
    """Validate an entry's type and path; return the path as a list of parts."""
    name = info.filename.replace('\\', '/')
    kind = stat.S_IFMT(info.external_attr >> 16)
    if kind == stat.S_IFLNK:
        raise UnsafeArchive(f'Symbolic link in archive: {name}')
    if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
        raise UnsafeArchive(f'Special file in archive: {name}')
    if name.startswith('/') or re.match(r'^[A-Za-z]:', name):
        raise UnsafeArchive(f'Absolute path in archive: {name}')
    parts = [p for p in name.split('/') if p not in ('', '.')]
    if '..' in parts:
        raise UnsafeArchive(f'Path escapes the project (zip-slip): {name}')
    if not parts and not info.is_dir():
        raise UnsafeArchive('Entry with an empty name')
    return parts


def _skip_reason(info, parts):
    lowered = [p.lower() for p in parts]
    name = lowered[-1]
    if any(p in SKIP_DIRS for p in lowered[:-1]):
        return 'excluded folder'
    if any(p.startswith('.env') for p in lowered):
        return 'environment or secrets file'
    if name.endswith(SECRET_SUFFIXES) or name.startswith('id_rsa'):
        return 'key or certificate file'
    if any(':' in p or p != p.rstrip(' .') or WINDOWS_RESERVED.match(p) for p in parts):
        return 'file name not allowed on Windows'
    if info.flag_bits & 0x1:
        return 'encrypted'
    if name.endswith(MODEL_SUFFIXES):
        return 'model file (never loaded)'
    if name.endswith(IMAGE_SUFFIXES):
        return 'image'
    if name.endswith(ARCHIVE_SUFFIXES):
        return 'nested archive (not extracted)'
    if name.endswith(DATA_SUFFIXES) and info.file_size > MAX_DATA_FILE_BYTES:
        return 'large data file'
    if info.file_size > MAX_FILE_BYTES:
        return 'file too large'
    return None


def _write_entry(archive, info, root, parts, total_so_far):
    """Stream one entry to disk, enforcing limits on the real byte count."""
    target = os.path.join(root, *parts)
    if not os.path.realpath(target).startswith(os.path.realpath(root) + os.sep):
        raise UnsafeArchive(f'Path escapes the project: {info.filename}')
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        output = open(target, 'xb')
    except (FileExistsError, NotADirectoryError, IsADirectoryError):
        return None

    written = 0
    with output, archive.open(info) as source:
        while chunk := source.read(_CHUNK):
            written += len(chunk)
            if written > MAX_FILE_BYTES:
                raise UnsafeArchive(f'File is larger than its header claims: {info.filename}')
            if total_so_far + written > MAX_TOTAL_BYTES:
                raise UnsafeArchive(f'Extracted size exceeds {MAX_TOTAL_BYTES} bytes')
            output.write(chunk)
    return written
