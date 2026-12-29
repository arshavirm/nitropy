"""Target-specific compiler and linker profiles for Nitro project builds."""

from __future__ import annotations

import os
import shutil
from fnmatch import fnmatchcase
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


class ToolchainError(Exception):
    """Raised for missing, invalid, or incompatible toolchain profiles."""


@dataclass(frozen=True)
class Toolchain:
    name: str
    targets: tuple[str, ...]
    compilers: tuple[str, ...]
    linkers: tuple[str, ...]
    object_suffix: str
    executable_suffix: str
    compile_args: tuple[str, ...]
    link_args: tuple[str, ...]
    source: Path

    def supports(self, target: str) -> bool:
        return any(
            fnmatchcase(target.lower(), pattern.lower()) for pattern in self.targets
        )

    def command(self, stage: str, values: Mapping[str, str]) -> list[str]:
        template = self.compile_args if stage == "compile" else self.link_args
        try:
            return [argument.format_map(values) for argument in template]
        except (KeyError, ValueError) as error:
            raise ToolchainError(
                f"invalid {stage} argument template in toolchain {self.name!r}: {error}"
            ) from error


def _string_array(
    value: object, field: str, *, allow_string: bool = False
) -> tuple[str, ...]:
    if allow_string and isinstance(value, str):
        value = [value]
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item for item in value)
    ):
        raise ToolchainError(
            f"toolchain field {field!r} must be a non-empty string array"
        )
    return tuple(value)


def load_toolchain(path: Path) -> Toolchain:
    path = path.expanduser().resolve()
    try:
        with path.open("rb") as profile:
            raw = tomllib.load(profile)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ToolchainError(
            f"cannot read toolchain profile {path}: {error}"
        ) from error
    settings = raw.get("toolchain")
    if not isinstance(settings, dict):
        raise ToolchainError(f"{path} must contain a [toolchain] table")

    name = settings.get("name", path.stem)
    if not isinstance(name, str) or not name:
        raise ToolchainError(f"{path}: toolchain name must be a non-empty string")
    targets = _string_array(settings.get("targets"), "targets")
    compilers = _string_array(settings.get("compiler"), "compiler", allow_string=True)
    linkers = _string_array(settings.get("linker"), "linker", allow_string=True)
    object_suffix = settings.get("object_suffix", ".o")
    executable_suffix = settings.get("executable_suffix", "")
    if not isinstance(object_suffix, str) or not object_suffix.startswith("."):
        raise ToolchainError(f"{path}: object_suffix must start with a dot")
    if not isinstance(executable_suffix, str):
        raise ToolchainError(f"{path}: executable_suffix must be a string")
    compile_args = _string_array(settings.get("compile_args"), "compile_args")
    link_args = _string_array(settings.get("link_args"), "link_args")
    return Toolchain(
        name=name,
        targets=targets,
        compilers=compilers,
        linkers=linkers,
        object_suffix=object_suffix,
        executable_suffix=executable_suffix,
        compile_args=compile_args,
        link_args=link_args,
        source=path,
    )


def bundled_toolchains() -> tuple[Toolchain, ...]:
    directory = Path(__file__).with_name("toolchains")
    return tuple(load_toolchain(path) for path in sorted(directory.glob("*.toml")))


def custom_toolchain_dirs(project_root: Path | None = None) -> tuple[Path, ...]:
    directories: list[Path] = []
    if project_root is not None:
        directories.append(project_root / "toolchains")
    override = os.environ.get("NITRO_TOOLCHAIN_DIR")
    if override:
        directories.extend(
            Path(item).expanduser() for item in override.split(os.pathsep) if item
        )
    if os.name == "nt":
        app_data = os.environ.get("APPDATA")
        if app_data:
            directories.append(Path(app_data) / "Nitro" / "toolchains")
        directories.append(Path.home() / ".nitro" / "toolchains")
    else:
        directories.extend(
            (
                Path.home() / ".config" / "nitro" / "toolchains",
                Path.home() / ".nitro" / "toolchains",
            )
        )
    unique: list[Path] = []
    seen: set[str] = set()
    for directory in directories:
        key = str(directory.expanduser().resolve())
        if key not in seen:
            seen.add(key)
            unique.append(Path(key))
    return tuple(unique)


def available_toolchains(project_root: Path | None = None) -> tuple[Toolchain, ...]:
    custom: list[Toolchain] = []
    for directory in custom_toolchain_dirs(project_root):
        if directory.is_dir():
            custom.extend(
                load_toolchain(path) for path in sorted(directory.glob("*.toml"))
            )
    return (*bundled_toolchains(), *custom)


def resolve_toolchain(
    target: str,
    selection: str | None = None,
    project_root: Path | None = None,
) -> Toolchain:
    profiles = available_toolchains(project_root)
    if selection:
        selected_path = Path(selection).expanduser()
        if selected_path.is_file():
            profile = load_toolchain(selected_path)
        else:
            profile_name = selected_path.stem
            candidates = [
                profile for profile in profiles if profile.name == profile_name
            ]
            if not candidates:
                known = ", ".join(profile.name for profile in profiles) or "none"
                search_dirs = ", ".join(
                    str(path) for path in custom_toolchain_dirs(project_root)
                )
                raise ToolchainError(
                    f"unknown toolchain {selection!r}; available toolchains: {known}; "
                    f"custom profiles can be placed in: {search_dirs}"
                )
            profile = candidates[-1]
        if not profile.supports(target):
            supported = ", ".join(profile.targets)
            raise ToolchainError(
                f"toolchain {profile.name!r} does not support target {target!r}; "
                f"supported targets: {supported}"
            )
        return profile

    for profile in reversed(profiles):
        if profile.supports(target):
            return profile
    supported = (
        ", ".join(
            dict.fromkeys(
                target_name for profile in profiles for target_name in profile.targets
            )
        )
        or "none"
    )
    raise ToolchainError(
        f"no toolchain profile supports target {target!r}; supported targets: {supported}. "
        "Add a custom profile or pass --toolchain PROFILE."
    )


def find_executable(candidates: tuple[str, ...], description: str) -> str:
    for candidate in candidates:
        found = shutil.which(candidate)
        if found:
            return found
        path = Path(candidate).expanduser()
        if path.is_file():
            return str(path.resolve())
    choices = ", ".join(candidates)
    raise ToolchainError(f"could not find {description}; tried: {choices}")
