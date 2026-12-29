"""Nitro project configuration and build orchestration."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from . import Backend, Codegen, ModuleLoader
from .toolchains import (
    ToolchainError,
    available_toolchains,
    find_executable,
    resolve_toolchain,
)

CONFIG_NAME = "nitro_build"


def _target_architecture(target: str) -> str:
    architecture = target.split("-", 1)[0].lower()
    if architecture in {"arm64", "aarch64"}:
        return "aarch64"
    return architecture


class ProjectError(Exception):
    """Raised for invalid Nitro project configuration or build failures."""


@dataclass(frozen=True)
class ProjectConfig:
    root: Path
    name: str
    author: str
    license: str
    version: str
    project_url: str | None
    source_dir: str
    entry: str | None
    library: bool
    optimization: int
    target: str | None
    output: str | None
    cc: str
    link_args: tuple[str, ...]
    subprojects: tuple[str, ...]
    packages: tuple[str, ...]
    commands: Mapping[str, tuple[str, ...]]


def _table(value: object, name: str) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ProjectError(f"{name} must be a TOML table")
    return value


def _string(table: dict, name: str, default: str | None = None) -> str | None:
    value = table.get(name, default)
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ProjectError(f"{name} must be a non-empty string")
    return value


def _string_list(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise ProjectError(f"{name} must be an array of non-empty strings")
    return tuple(value)


def load_project(root: Path) -> ProjectConfig:
    root = root.resolve()
    config_path = root / CONFIG_NAME
    if not config_path.is_file():
        raise ProjectError(f"no {CONFIG_NAME} file found in {root}")
    try:
        with config_path.open("rb") as config_file:
            raw = tomllib.load(config_file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ProjectError(f"cannot read {config_path}: {error}") from error

    project = _table(raw.get("project"), "[project]")
    options = _table(raw.get("options"), "[options]")
    toolchain = _table(raw.get("toolchain"), "[toolchain]")
    dependencies = _table(raw.get("dependencies"), "[dependencies]")
    raw_commands = _table(raw.get("commands"), "[commands]")

    name = _string(project, "name")
    version = _string(project, "version", "0.1.0")
    author = project.get("author", "")
    if not isinstance(author, str):
        raise ProjectError("[project].author must be a string")
    license_name = _string(project, "license", "MIT")
    source_dir = _string(project, "source_dir", "src")
    project_url_value = project.get("project_url")
    if project_url_value is not None and not isinstance(project_url_value, str):
        raise ProjectError("[project].project_url must be a string")
    project_url = (
        project_url_value.strip() or None if project_url_value is not None else None
    )
    if name is None:
        raise ProjectError("[project].name is required")
    if name in {".", ".."} or Path(name).name != name:
        raise ProjectError("[project].name must be a single file-safe name")
    optimization = options.get("optimization", 0)
    if (
        not isinstance(optimization, int)
        or isinstance(optimization, bool)
        or optimization not in range(4)
    ):
        raise ProjectError("[options].optimization must be an integer from 0 through 3")
    library = options.get("library", False)
    if not isinstance(library, bool):
        raise ProjectError("[options].library must be true or false")

    cc = _string(toolchain, "cc", "auto")
    link_args_value = toolchain.get("link_args", [])
    link_args = _string_list(link_args_value, "[toolchain].link_args")
    subprojects = _string_list(
        dependencies.get("subprojects", []), "[dependencies].subprojects"
    )
    packages = _string_list(dependencies.get("packages", []), "[dependencies].packages")
    commands: dict[str, tuple[str, ...]] = {}
    for command_name, command_value in raw_commands.items():
        if not isinstance(command_name, str) or not command_name:
            raise ProjectError("command names must be non-empty strings")
        if isinstance(command_value, str):
            command = tuple(shlex.split(command_value, posix=os.name != "nt"))
        elif isinstance(command_value, list):
            command = _string_list(command_value, f"[commands].{command_name}")
        else:
            raise ProjectError(
                f"[commands].{command_name} must be a string or string array"
            )
        if not command:
            raise ProjectError(f"[commands].{command_name} cannot be empty")
        commands[command_name] = command

    return ProjectConfig(
        root=root,
        name=name,
        author=author,
        license=license_name or "MIT",
        version=version or "0.1.0",
        project_url=project_url or None,
        source_dir=source_dir or "src",
        entry=_string(options, "entry"),
        library=library,
        optimization=optimization,
        target=_string(options, "target"),
        output=_string(options, "output"),
        cc=cc or "auto",
        link_args=link_args,
        subprojects=subprojects,
        packages=packages,
        commands=commands,
    )


def find_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / CONFIG_NAME).is_file():
            return candidate
    raise ProjectError(f"no {CONFIG_NAME} project found from {current}")


def create_project(name: str, parent: Path | None = None) -> Path:
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ProjectError("project name must be a single directory name")
    project_root = (parent or Path.cwd()).resolve() / name
    try:
        project_root.mkdir(parents=False, exist_ok=False)
        (project_root / "src").mkdir()
        (project_root / ".build").mkdir()
        (project_root / ".gitignore").write_text(".build/\n", encoding="utf-8")
        (project_root / "nitro_build").write_text(
            f"""[project]\nname = {json.dumps(name)}\nauthor = ""\nlicense = "MIT"\nversion = "0.1.0"\nproject_url = ""\nsource_dir = "src"\n\n[options]\nentry = "main"\nlibrary = false\noptimization = 0\n# target = "x86_64-pc-windows-msvc"\n\n[dependencies]\nsubprojects = []\npackages = []\n\n[commands]\n# build-docs = ["mkdocs", "build"]\n""",
            encoding="utf-8",
        )
        (project_root / "src" / "main.nitro").write_text(
            "entry main {\n    // Nitro program entry point\n}\n", encoding="utf-8"
        )
    except OSError as error:
        raise ProjectError(f"cannot create project {project_root}: {error}") from error
    return project_root


def clean_project(config: ProjectConfig) -> bool:
    build_dir = config.root / ".build"
    if not build_dir.exists() and not build_dir.is_symlink():
        return False
    resolved_root = config.root.resolve()
    resolved_build = build_dir.resolve()
    if resolved_build.parent != resolved_root or resolved_build.name != ".build":
        raise ProjectError(
            f"refusing to clean build directory outside the project: {build_dir}"
        )
    if build_dir.is_dir():
        shutil.rmtree(build_dir)
    else:
        build_dir.unlink()
    return True


def build_project(
    config: ProjectConfig,
    *,
    entry: str | None = None,
    library: bool | None = None,
    optimization: int | None = None,
    target: str | None = None,
    toolchain: str | None = None,
    cc: str | None = None,
    warning_handler=None,
) -> Path:
    source_root = (config.root / config.source_dir).resolve()
    try:
        source_root.relative_to(config.root.resolve())
    except ValueError as error:
        raise ProjectError("project source_dir must stay inside the project") from error
    build_root = (config.root / ".build").resolve()
    if source_root == build_root or build_root in source_root.parents:
        raise ProjectError("project source_dir cannot be inside .build")
    source_files = (
        tuple(sorted(source_root.rglob("*.nitro"))) if source_root.is_dir() else ()
    )
    if not source_files:
        raise ProjectError(f"no .nitro source files found under {source_root}")
    if config.subprojects:
        raise ProjectError(
            "sub-project builds are not implemented yet; remove [dependencies].subprojects entries"
        )
    if config.packages:
        raise ProjectError(
            "package resolution is not implemented yet; remove [dependencies].packages entries"
        )

    selected_entry = entry if entry is not None else config.entry
    is_library = config.library if library is None else library
    level = config.optimization if optimization is None else optimization
    selected_target = target if target is not None else config.target
    if level not in range(4):
        raise ProjectError("optimization level must be between 0 and 3")

    selected_target = selected_target or Backend.default_target_triple()
    try:
        profile = resolve_toolchain(selected_target, toolchain, config.root)
        compiler_name = cc or (None if config.cc == "auto" else config.cc)
        compiler = find_executable(
            (compiler_name,) if compiler_name else profile.compilers,
            "Nitro IR compiler",
        )
        linker = (
            None if is_library else find_executable(profile.linkers, "target linker")
        )
    except ToolchainError as error:
        raise ProjectError(str(error)) from error
    if not is_library and selected_entry is None:
        raise ProjectError("an executable build requires [options].entry")

    try:
        programs, _ = ModuleLoader.load_modules(
            tuple(str(path) for path in source_files)
        )
        module = Codegen.compile_programs(
            programs,
            entry_name=selected_entry,
            library_mode=is_library,
            target_triple=selected_target,
            warning_handler=warning_handler,
        )
        Codegen.verify_module(module)
    except (ModuleLoader.SourceLoadError, Codegen.CodegenError) as error:
        raise ProjectError(str(error)) from error

    build_dir = config.root / ".build"
    build_dir.mkdir(parents=True, exist_ok=True)
    object_path = (build_dir / f"{config.name}{profile.object_suffix}").resolve()
    try:
        object_path.relative_to(build_dir.resolve())
    except ValueError as error:
        raise ProjectError("project object output must stay inside .build") from error
    output_name = config.output or config.name
    output_path = (build_dir / output_name).resolve()
    try:
        output_path.relative_to(build_dir.resolve())
    except ValueError as error:
        raise ProjectError("build output must stay inside .build") from error
    if (
        not is_library
        and profile.executable_suffix
        and output_path.suffix.lower() != profile.executable_suffix.lower()
    ):
        output_path = output_path.with_suffix(profile.executable_suffix)
    try:
        ir_handle = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".ll",
            prefix=f".{config.name}.",
            dir=build_dir,
            delete=False,
        )
        ir_path = Path(ir_handle.name)
        try:
            with ir_handle:
                ir_handle.write(str(module))
            command_values = {
                "target": selected_target,
                "optimization": str(level),
                "input": str(ir_path),
                "object": str(object_path),
                "output": str(output_path),
                "entry": selected_entry or "",
                "architecture": _target_architecture(selected_target),
            }
            compiler_process = subprocess.run(
                [compiler, *profile.command("compile", command_values)],
                cwd=config.root,
                check=False,
            )
            if compiler_process.returncode != 0:
                raise ProjectError(
                    f"toolchain compiler {compiler!r} failed with exit code "
                    f"{compiler_process.returncode}"
                )
            if not object_path.is_file():
                raise ProjectError(
                    f"toolchain compiler {compiler!r} succeeded without creating "
                    f"the object file {object_path}"
                )
        finally:
            ir_path.unlink(missing_ok=True)
        if is_library:
            return object_path
        assert linker is not None
        output_path.parent.mkdir(parents=True, exist_ok=True)
        link_values = {**command_values, "input": str(object_path)}
        process = subprocess.run(
            [
                linker,
                *profile.command("link", link_values),
                *config.link_args,
            ],
            cwd=config.root,
            check=False,
        )
        if process.returncode != 0:
            raise ProjectError(
                f"toolchain linker {linker!r} failed with exit code "
                f"{process.returncode}"
            )
        if not output_path.is_file():
            raise ProjectError(
                f"toolchain linker {linker!r} succeeded without creating "
                f"the executable {output_path}"
            )
    except (OSError, Codegen.CodegenError, ToolchainError) as error:
        raise ProjectError(f"build failed: {error}") from error
    return output_path


def run_project_command(
    config: ProjectConfig, command_name: str, extra_args: Sequence[str] = ()
) -> int:
    try:
        command = config.commands[command_name]
    except KeyError as error:
        available = ", ".join(sorted(config.commands)) or "none"
        raise ProjectError(
            f"unknown project command {command_name!r}; available commands: {available}"
        ) from error
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]
    try:
        return subprocess.run(
            [*command, *extra_args], cwd=config.root, check=False
        ).returncode
    except OSError as error:
        raise ProjectError(
            f"cannot run project command {command_name!r}: {error}"
        ) from error
