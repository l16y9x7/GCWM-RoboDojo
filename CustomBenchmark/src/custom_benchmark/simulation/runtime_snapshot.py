"""Complete, standard-library-only inventory of the private engine snapshot."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import os
from pathlib import Path, PurePosixPath
import re


SOURCE_SUFFIXES = {'.py', '.yml', '.yaml', '.json'}
IGNORED_DIRECTORIES = {'__pycache__', '.git', '.pytest_cache', '.mypy_cache', '.ruff_cache'}
MANIFEST_NAME = 'vendor_manifest.json'
_SHA256 = re.compile(r'[0-9a-f]{64}\Z')


def runtime_source_files(root):
    """Inventory executable/configuration files, excluding generated caches."""
    root = Path(root).resolve(strict=True)
    result = set()
    for current, directories, files in os.walk(root, followlinks=False):
        directories[:] = sorted(name for name in directories if name not in IGNORED_DIRECTORIES)
        for name in directories:
            if (Path(current) / name).is_symlink():
                raise RuntimeError('Runtime directory must not be a symlink: ' + str(Path(current) / name))
        for name in files:
            path = Path(current) / name
            relative = path.relative_to(root).as_posix()
            if path.suffix.lower() not in SOURCE_SUFFIXES or relative == MANIFEST_NAME:
                continue
            if path.is_symlink():
                raise RuntimeError('Runtime source must not be a symlink: ' + relative)
            result.add(relative)
    return result


def entry_path(root, relative):
    if not isinstance(relative, str) or not relative or '\\' in relative or ':' in relative:
        raise RuntimeError('Unsafe runtime manifest path: ' + repr(relative))
    path = PurePosixPath(relative)
    if path.is_absolute() or '..' in path.parts or path.as_posix() != relative or relative == '.':
        raise RuntimeError('Unsafe runtime manifest path: ' + repr(relative))
    target = Path(root) / relative
    if target.is_symlink() or not target.resolve().is_relative_to(Path(root).resolve()):
        raise RuntimeError('Runtime manifest path escapes the snapshot: ' + relative)
    return target


def _records(manifest, *, require_authored=True):
    if not isinstance(manifest.get('files'), list) or not manifest['files']:
        raise RuntimeError('Runtime manifest has no vendored files')
    if require_authored and not isinstance(manifest.get('authored_files'), list):
        raise RuntimeError('Runtime manifest is missing authored_files; refresh the complete snapshot')
    authored = manifest.get('authored_files', [])
    if not isinstance(authored, list):
        raise RuntimeError('Runtime authored_files must be a list')
    seen = set()
    result = []
    for owner, records in (('vendored', manifest['files']), ('authored', authored)):
        for record in records:
            if not isinstance(record, dict) or not isinstance(record.get('path'), str):
                raise RuntimeError('Invalid runtime file record')
            if record['path'] in seen:
                raise RuntimeError('Duplicate runtime file ownership: ' + record['path'])
            if not isinstance(record.get('sha256'), str) or not _SHA256.fullmatch(record['sha256']):
                raise RuntimeError('Invalid runtime SHA256: ' + record['path'])
            seen.add(record['path'])
            result.append((owner, record))
    return result


def verify_runtime_manifest(root, manifest):
    records = _records(manifest)
    declared = {record['path'] for _, record in records}
    unlisted = runtime_source_files(root) - declared
    errors = []
    for _, record in records:
        path = entry_path(root, record['path'])
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            errors.append(record['path'])
    if errors or unlisted:
        details = []
        if errors:
            details.append('missing or changed files: ' + ', '.join(sorted(errors)))
        if unlisted:
            details.append('unlisted runtime files: ' + ', '.join(sorted(unlisted)))
        raise RuntimeError('Runtime integrity mismatch: ' + '; '.join(details))
    return {'verified_files': len(records), 'vendored_files': len(manifest['files']),
            'authored_files': len(manifest['authored_files']),
            'source_revision': manifest.get('source_revision')}


def refreshed_manifest(root, manifest):
    """Refresh installed hashes while preserving source provenance and ownership.

    Missing previously declared files fail closed. Removing one intentionally
    requires reviewing/removing its manifest entry before refreshing.
    """
    records = _records(manifest, require_authored=False)
    result = deepcopy(manifest)
    old_authored = {record['path']: record for owner, record in records if owner == 'authored'}
    vendored_paths = {record['path'] for record in result['files']}
    for _, record in records:
        if not entry_path(root, record['path']).is_file():
            raise RuntimeError('Cannot refresh missing runtime file: ' + record['path'])
    for record in result['files']:
        record['sha256'] = hashlib.sha256(entry_path(root, record['path']).read_bytes()).hexdigest()
        record['modified'] = record['sha256'] != record['source_sha256']
    result['authored_files'] = []
    for relative in sorted(runtime_source_files(root) - vendored_paths):
        record = deepcopy(old_authored.get(relative, {'path': relative}))
        record['sha256'] = hashlib.sha256(entry_path(root, relative).read_bytes()).hexdigest()
        result['authored_files'].append(record)
    verify_runtime_manifest(root, result)
    return result
