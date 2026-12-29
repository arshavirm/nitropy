"""Resolve Nitro project dependencies into the build cache."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit


class PackageError(Exception):
    """Raised when a package cannot be resolved or validated."""


@dataclass(frozen=True)
class PackageSpec:
    name: str
    kind: str
    location: str
    revision: str | None = None
    sha256: str | None = None

    def identity(self) -> str:
        return json.dumps(
            (self.name, self.kind, self.location, self.revision, self.sha256),
            separators=(",", ":"),
        )


@dataclass(frozen=True)
class ResolvedPackage:
    name: str
    root: Path
    source_root: Path
    manifest: Path


def _safe_name(name: str) -> bool:
    return bool(name) and name not in {".", ".."} and Path(name).name == name


def parse_package_specs(value: object) -> tuple[PackageSpec, ...]:
    """Read package tables, with legacy string arrays accepted for migration."""
    specs: list[PackageSpec] = []
    if isinstance(value, list):
        entries = []
        for location in value:
            if not isinstance(location, str) or not location.strip():
                raise PackageError("[dependencies].packages entries must be strings")
            parsed_url = urlsplit(location)
            normalized = (
                Path(parsed_url.path).stem if parsed_url.scheme else Path(location).stem
            )
            name = normalized or "package"
            entries.append((name, location))
    elif isinstance(value, dict):
        entries = list(value.items())
    elif value is None:
        entries = []
    else:
        raise PackageError("[dependencies].packages must be a table")

    names: set[str] = set()
    for name, declaration in entries:
        if not isinstance(name, str) or not _safe_name(name):
            raise PackageError(f"invalid package name: {name!r}")
        if name in names:
            raise PackageError(f"duplicate package name: {name!r}")
        names.add(name)
        revision = sha256 = None
        if isinstance(declaration, str):
            location = declaration.strip()
            if not location:
                raise PackageError(f"package {name!r} has an empty source")
            if location.startswith("git+"):
                kind, location = "git", location[4:]
            elif location.startswith(("https://", "http://")):
                kind = "url"
            else:
                kind = "path"
        elif isinstance(declaration, dict):
            sources = [key for key in ("path", "url", "git") if key in declaration]
            if len(sources) != 1:
                raise PackageError(
                    f"package {name!r} must specify exactly one of path, url, or git"
                )
            kind = sources[0]
            location = declaration[kind]
            revision = declaration.get("rev")
            sha256 = declaration.get("sha256")
            if not isinstance(location, str) or not location.strip():
                raise PackageError(
                    f"package {name!r} source must be a non-empty string"
                )
            if revision is not None and (not isinstance(revision, str) or not revision):
                raise PackageError(f"package {name!r} rev must be a non-empty string")
            if sha256 is not None and (
                not isinstance(sha256, str)
                or len(sha256) != 64
                or any(char not in "0123456789abcdefABCDEF" for char in sha256)
            ):
                raise PackageError(
                    f"package {name!r} sha256 must contain 64 hex digits"
                )
            if kind == "path" and (revision or sha256):
                raise PackageError(
                    f"package {name!r} path does not accept rev or sha256"
                )
            if kind == "url" and revision:
                raise PackageError(f"package {name!r} URL does not accept rev")
            if kind == "git" and sha256:
                raise PackageError(
                    f"package {name!r} Git source does not accept sha256"
                )
        else:
            raise PackageError(f"package {name!r} must be a string or table")
        specs.append(PackageSpec(name, kind, location, revision, sha256))
    return tuple(specs)


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _extract_zip(archive: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive) as package_zip:
        for member in package_zip.infolist():
            member_path = PurePosixPath(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise PackageError(
                    f"unsafe path in package archive: {member.filename!r}"
                )
            target = destination.joinpath(*member_path.parts)
            if not _within(target, destination):
                raise PackageError(
                    f"unsafe path in package archive: {member.filename!r}"
                )
        package_zip.extractall(destination)


def _extract_tar(archive: Path, destination: Path) -> None:
    with tarfile.open(archive, "r:*") as package_tar:
        for member in package_tar.getmembers():
            target = destination / member.name
            if (
                member.issym()
                or member.islnk()
                or not (member.isdir() or member.isfile())
                or not _within(target, destination)
            ):
                raise PackageError(f"unsafe path in package archive: {member.name!r}")
        package_tar.extractall(destination)


def _find_project_root(directory: Path) -> Path:
    if (directory / "nitro_build").is_file():
        return directory
    candidates = [
        child
        for child in directory.iterdir()
        if child.is_dir() and (child / "nitro_build").is_file()
    ]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise PackageError(f"package source has no nitro_build manifest: {directory}")
    raise PackageError(f"package archive contains multiple Nitro projects: {directory}")


def _git_checkout(spec: PackageSpec, destination: Path) -> None:
    git = shutil.which("git")
    if not git:
        raise PackageError("Git package dependencies require git to be installed")
    command = [git, "clone", "--depth", "1"]
    if not spec.revision:
        command.extend(("--", spec.location, str(destination)))
    else:
        command.extend(("--no-checkout", "--", spec.location, str(destination)))
    process = subprocess.run(command, text=True, capture_output=True, check=False)
    if process.returncode:
        detail = process.stderr.strip() or process.stdout.strip()
        raise PackageError(f"git clone for package {spec.name!r} failed: {detail}")
    if spec.revision:
        fetched = subprocess.run(
            [
                git,
                "-C",
                str(destination),
                "fetch",
                "--depth",
                "1",
                "origin",
                spec.revision,
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        if fetched.returncode:
            detail = fetched.stderr.strip() or fetched.stdout.strip()
            raise PackageError(f"git fetch for package {spec.name!r} failed: {detail}")
        checkout = subprocess.run(
            [git, "-C", str(destination), "checkout", "--detach", "FETCH_HEAD"],
            text=True,
            capture_output=True,
            check=False,
        )
        if checkout.returncode:
            detail = checkout.stderr.strip() or checkout.stdout.strip()
            raise PackageError(
                f"git checkout for package {spec.name!r} failed: {detail}"
            )


def materialize_package(
    spec: PackageSpec, project_root: Path, cache_root: Path
) -> Path:
    """Return a package project root, downloading archives/Git once per identity."""
    if spec.kind == "path":
        path = Path(spec.location).expanduser()
        if not path.is_absolute():
            path = project_root / path
        path = path.resolve()
        if not path.is_dir():
            raise PackageError(
                f"local package {spec.name!r} directory does not exist: {path}"
            )
        if not (path / "nitro_build").is_file():
            raise PackageError(
                f"local package {spec.name!r} has no nitro_build manifest: {path}"
            )
        return path

    identity = hashlib.sha256(spec.identity().encode("utf-8")).hexdigest()[:20]
    package_cache = cache_root / spec.name / identity
    if (package_cache / "nitro_build").is_file():
        return package_cache
    package_cache.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{identity}.", dir=package_cache.parent))
    try:
        if spec.kind == "git":
            checkout_dir = staging / "checkout"
            _git_checkout(spec, checkout_dir)
            source_root = _find_project_root(checkout_dir)
        else:
            archive = staging / "package.archive"
            try:
                with urllib.request.urlopen(spec.location, timeout=30) as response:
                    digest = hashlib.sha256()
                    with archive.open("wb") as output:
                        while chunk := response.read(1024 * 1024):
                            digest.update(chunk)
                            output.write(chunk)
            except OSError as error:
                raise PackageError(
                    f"cannot download package {spec.name!r}: {error}"
                ) from error
            if spec.sha256 and digest.hexdigest().lower() != spec.sha256.lower():
                raise PackageError(
                    f"package {spec.name!r} archive checksum mismatch: "
                    f"expected {spec.sha256}, got {digest.hexdigest()}"
                )
            unpacked = staging / "unpacked"
            unpacked.mkdir()
            try:
                if zipfile.is_zipfile(archive):
                    _extract_zip(archive, unpacked)
                elif tarfile.is_tarfile(archive):
                    _extract_tar(archive, unpacked)
                else:
                    raise PackageError(
                        f"URL package {spec.name!r} must be a ZIP or tar archive"
                    )
            finally:
                archive.unlink(missing_ok=True)
            source_root = _find_project_root(unpacked)
        if package_cache.exists():
            shutil.rmtree(package_cache)
        shutil.move(str(source_root), str(package_cache))
        return package_cache
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def package_source_inventory(
    source_root: Path, excluded_roots: tuple[Path, ...] = ()
) -> tuple[str, ...]:
    if not source_root.is_dir():
        raise PackageError(f"package source directory does not exist: {source_root}")
    return tuple(
        sorted(
            path.relative_to(source_root).as_posix()
            for path in source_root.rglob("*.nitro")
            if not any(
                path.resolve().is_relative_to(excluded.resolve())
                for excluded in excluded_roots
            )
        )
    )


def resolve_package_graph(config, cache_root: Path) -> tuple[ResolvedPackage, ...]:
    """Resolve direct and transitive package projects dependency-first."""
    from .project import load_project

    resolved: list[ResolvedPackage] = []
    complete: set[Path] = set()
    active: list[Path] = []

    def visit(parent_config, spec: PackageSpec) -> None:
        try:
            package_root = materialize_package(
                spec, parent_config.root, cache_root
            ).resolve()
            package_config = load_project(package_root)
        except (OSError, ValueError) as error:
            raise PackageError(
                f"cannot resolve package {spec.name!r}: {error}"
            ) from error
        if package_root in active:
            chain = " -> ".join(str(path.name) for path in (*active, package_root))
            raise PackageError(f"cyclic package dependency: {chain}")
        if package_root in complete:
            return
        if not package_config.library:
            raise PackageError(
                f"package {spec.name!r} must set [options].library = true"
            )
        if package_config.subprojects:
            raise PackageError(
                f"package {spec.name!r} declares subprojects, which Nitro does not support yet"
            )
        source_root = (package_root / package_config.source_dir).resolve()
        package_build_root = (package_root / ".build").resolve()
        if (
            not _within(source_root, package_root)
            or source_root == package_build_root
            or package_build_root in source_root.parents
        ):
            raise PackageError(f"package {spec.name!r} has an invalid source_dir")
        if not source_root.is_dir():
            raise PackageError(
                f"package {spec.name!r} source directory does not exist: {source_root}"
            )
        active.append(package_root)
        for child in package_config.packages:
            visit(package_config, child)
        active.pop()
        complete.add(package_root)
        resolved.append(
            ResolvedPackage(
                spec.name, package_root, source_root, package_root / "nitro_build"
            )
        )

    for package_spec in config.packages:
        visit(config, package_spec)
    return tuple(resolved)
