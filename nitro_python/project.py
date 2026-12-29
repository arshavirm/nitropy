"""Nitro project configuration and build orchestration."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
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
from .package_manager import (
    PackageError,
    PackageSpec,
    package_source_inventory,
    parse_package_specs,
    resolve_package_graph,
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
    packages: tuple[PackageSpec, ...]
    commands: Mapping[str, tuple[str, ...]]
    pre_build: tuple[tuple[str, ...], ...]
    post_build: tuple[tuple[str, ...], ...]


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


def _script_commands(value: object, name: str) -> tuple[tuple[str, ...], ...]:
    if value is None:
        return ()
    if value == []:
        return ()
    if isinstance(value, str):
        commands = (tuple(shlex.split(value, posix=os.name != "nt")),)
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        commands = (tuple(value),)
    elif isinstance(value, list) and all(
        isinstance(command, list)
        and command
        and all(isinstance(item, str) and item for item in command)
        for command in value
    ):
        commands = tuple(tuple(command) for command in value)
    else:
        raise ProjectError(
            f"{name} must be a command string, argv array, or array of argv arrays"
        )
    if any(not command for command in commands):
        raise ProjectError(f"{name} commands cannot be empty")
    return commands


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
    scripts = _table(raw.get("scripts"), "[scripts]")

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
    try:
        packages = parse_package_specs(dependencies.get("packages", {}))
    except PackageError as error:
        raise ProjectError(str(error)) from error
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
        pre_build=_script_commands(scripts.get("pre_build"), "[scripts].pre_build"),
        post_build=_script_commands(scripts.get("post_build"), "[scripts].post_build"),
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
            (
                f"[project]\nname = {json.dumps(name)}\n"
                'author = ""\nlicense = "MIT"\nversion = "0.1.0"\n'
                'project_url = ""\nsource_dir = "src"\n\n'
                '[options]\nentry = "main"\nlibrary = false\noptimization = 0\n'
                '# target = "x86_64-pc-windows-msvc"\n\n'
                "[dependencies]\nsubprojects = []\npackages = {}\n\n"
                "[scripts]\npre_build = []\npost_build = []\n\n"
                '[commands]\n# build-docs = ["mkdocs", "build"]\n'
            ),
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_files(paths: Sequence[Path]) -> dict[str, str]:
    """Hash independent build inputs concurrently when there is enough work."""
    unique = tuple(dict.fromkeys(path.resolve() for path in paths))
    if len(unique) < 8:
        return {str(path): _sha256_file(path) for path in unique}

    workers = min(32, len(unique))
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="nitro-hash"
    ) as executor:
        hashes = executor.map(_sha256_file, unique)
        return {str(path): digest for path, digest in zip(unique, hashes)}


def _digest(value: object) -> str:
    serialized = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _executable_identity(executable: str) -> tuple[str, int, int]:
    path = Path(executable).resolve()
    try:
        stat = path.stat()
        return str(path), stat.st_size, stat.st_mtime_ns
    except OSError:
        return str(path), 0, 0


def _read_build_state(path: Path) -> dict:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_build_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _run_build_scripts(
    commands: tuple[tuple[str, ...], ...],
    stage: str,
    config: ProjectConfig,
    *,
    build_dir: Path,
    target: str,
    output: Path,
    toolchain: str,
) -> None:
    environment = os.environ.copy()
    environment.update(
        {
            "NITRO_PROJECT_DIR": str(config.root),
            "NITRO_SOURCE_DIR": str((config.root / config.source_dir).resolve()),
            "NITRO_BUILD_DIR": str(build_dir),
            "NITRO_TARGET": target,
            "NITRO_OUTPUT": str(output),
            "NITRO_TOOLCHAIN": toolchain,
        }
    )
    replacements = {
        "project_root": str(config.root),
        "source_dir": str((config.root / config.source_dir).resolve()),
        "build_dir": str(build_dir),
        "target": target,
        "output": str(output),
        "toolchain": toolchain,
    }
    for index, command in enumerate(commands, start=1):
        expanded = [
            re.sub(
                r"\{(project_root|source_dir|build_dir|target|output|toolchain)\}",
                lambda match: replacements[match.group(1)],
                argument,
            )
            for argument in command
        ]
        try:
            process = subprocess.run(
                expanded, cwd=config.root, env=environment, check=False
            )
        except OSError as error:
            raise ProjectError(
                f"cannot run {stage} script {index} ({expanded[0]!r}): {error}"
            ) from error
        if process.returncode != 0:
            raise ProjectError(
                f"{stage} script {index} ({expanded[0]!r}) failed with exit code "
                f"{process.returncode}"
            )


def _package_cache_inputs(packages, previous_state: dict) -> tuple[dict, bool]:
    inventories = {
        str(package.root): package_source_inventory(
            package.source_root, (package.root / ".build",)
        )
        for package in packages
    }
    previous_inventories = previous_state.get("package_inventories")
    inventory_matches = previous_inventories == {
        path: list(files) for path, files in inventories.items()
    }
    source_hashes: dict[str, str] = {}
    if inventory_matches:
        previous_paths = tuple(
            Path(filename)
            for filename in previous_state.get("package_source_paths", [])
        )
        if any(not path.is_file() for path in previous_paths):
            inventory_matches = False
        else:
            source_hashes = _sha256_files(previous_paths)
    return (
        {
            "inventories": {path: list(files) for path, files in inventories.items()},
            "source_hashes": source_hashes,
        },
        inventory_matches,
    )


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
    progress_handler=None,
) -> Path:
    source_root = (config.root / config.source_dir).resolve()
    try:
        source_root.relative_to(config.root.resolve())
    except ValueError as error:
        raise ProjectError("project source_dir must stay inside the project") from error
    build_root = (config.root / ".build").resolve()
    if source_root == build_root or build_root in source_root.parents:
        raise ProjectError("project source_dir cannot be inside .build")
    if config.subprojects:
        raise ProjectError(
            "sub-project builds are not implemented yet; remove [dependencies].subprojects entries"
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
    result_path = object_path if is_library else output_path
    _run_build_scripts(
        config.pre_build,
        "pre-build",
        config,
        build_dir=build_dir,
        target=selected_target,
        output=result_path,
        toolchain=profile.name,
    )

    source_files = (
        tuple(
            path
            for path in sorted(source_root.rglob("*.nitro"))
            if not path.resolve().is_relative_to(build_dir.resolve())
        )
        if source_root.is_dir()
        else ()
    )
    if not source_files:
        raise ProjectError(f"no .nitro source files found under {source_root}")
    state_path = build_dir / "nitro-build-state.json"
    previous_state = _read_build_state(state_path)
    try:
        packages = resolve_package_graph(config, build_dir / "packages")
        package_cache, package_inventories_match = _package_cache_inputs(
            packages, previous_state
        )
    except PackageError as error:
        raise ProjectError(str(error)) from error

    compile_input_hashes = _sha256_files(
        (
            *source_files,
            *(package.manifest for package in packages if package.manifest.is_file()),
        )
    )
    root_hashes = {
        str(path.resolve()): compile_input_hashes[str(path.resolve())]
        for path in source_files
    }
    package_manifest_hashes = {
        str(package.manifest.resolve()): compile_input_hashes[
            str(package.manifest.resolve())
        ]
        for package in packages
        if package.manifest.is_file()
    }
    package_specs = [spec.identity() for spec in config.packages]
    compile_settings = {
        "project": config.name,
        "source_dir": config.source_dir,
        "entry": selected_entry,
        "library": is_library,
        "optimization": level,
        "target": selected_target,
        "profile": profile.name,
        "profile_compile": {
            "arguments": profile.compile_args,
            "compiler_candidates": profile.compilers,
            "object_suffix": profile.object_suffix,
        },
        "compiler": _executable_identity(compiler),
        "compiler_override": cc,
        "root_sources": root_hashes,
        "package_specs": package_specs,
        "package_manifests": package_manifest_hashes,
        "package_inventories": package_cache["inventories"],
        "package_sources": package_cache["source_hashes"],
    }
    compile_key = _digest(compile_settings)
    object_hash = _sha256_file(object_path) if object_path.is_file() else None
    compile_cache_hit = (
        package_inventories_match
        and previous_state.get("compile_key") == compile_key
        and object_hash is not None
        and previous_state.get("object_hash") == object_hash
    )

    loaded_source_paths: tuple[Path, ...] = ()
    if not compile_cache_hit:
        if progress_handler:
            progress_handler("compiling Nitro modules")
        try:
            search_paths = (source_root, *(package.source_root for package in packages))
            programs, _ = ModuleLoader.load_modules(
                tuple(str(path) for path in source_files),
                tuple(search_paths),
            )
            loaded_source_paths = tuple(
                Path(program.source_path).resolve()
                for program in programs.values()
                if program.source_path
            )
            package_source_paths = [
                str(path)
                for path in loaded_source_paths
                if any(path.is_relative_to(package.source_root) for package in packages)
            ]
            package_cache["source_hashes"] = _sha256_files(
                tuple(map(Path, package_source_paths))
            )
            compile_settings["package_sources"] = package_cache["source_hashes"]
            compile_key = _digest(compile_settings)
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
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".ll",
                prefix=f".{config.name}.",
                dir=build_dir,
                delete=False,
            ) as ir_handle:
                ir_path = Path(ir_handle.name)
                ir_handle.write(str(module))
            try:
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
        except (OSError, Codegen.CodegenError, ToolchainError) as error:
            raise ProjectError(f"build failed: {error}") from error
        object_hash = _sha256_file(object_path)
    elif progress_handler:
        progress_handler("reusing cached object file")

    link_key = _digest(
        {
            "compile_key": compile_key,
            "object_hash": object_hash,
            "linker": _executable_identity(linker) if linker else None,
            "link_args": [*profile.link_args, *config.link_args],
            "linker_candidates": profile.linkers,
            "executable_suffix": profile.executable_suffix,
            "output": str(output_path),
        }
    )
    output_hash = _sha256_file(output_path) if output_path.is_file() else None
    link_cache_hit = is_library or (
        compile_cache_hit
        and previous_state.get("link_key") == link_key
        and output_hash is not None
        and previous_state.get("output_hash") == output_hash
    )
    if is_library:
        output_hash = None
    elif not link_cache_hit:
        assert linker is not None
        if progress_handler:
            progress_handler("linking executable")
        command_values = {
            "target": selected_target,
            "optimization": str(level),
            "input": str(object_path),
            "object": str(object_path),
            "output": str(output_path),
            "entry": selected_entry or "",
            "architecture": _target_architecture(selected_target),
        }
        process = subprocess.run(
            [linker, *profile.command("link", command_values), *config.link_args],
            cwd=config.root,
            check=False,
        )
        if process.returncode != 0:
            raise ProjectError(
                f"toolchain linker {linker!r} failed with exit code {process.returncode}"
            )
        if not output_path.is_file():
            raise ProjectError(
                f"toolchain linker {linker!r} succeeded without creating "
                f"the executable {output_path}"
            )
        output_hash = _sha256_file(output_path)
    elif progress_handler:
        progress_handler("reusing cached executable")

    if not compile_cache_hit:
        package_source_paths = [
            str(path)
            for path in loaded_source_paths
            if any(path.is_relative_to(package.source_root) for package in packages)
        ]
        package_cache["source_hashes"] = _sha256_files(
            tuple(map(Path, package_source_paths))
        )
    else:
        package_source_paths = previous_state.get("package_source_paths", [])
    _write_build_state(
        state_path,
        {
            "compile_key": compile_key,
            "link_key": link_key,
            "object_hash": object_hash,
            "output_hash": output_hash,
            "package_inventories": package_cache["inventories"],
            "package_source_paths": package_source_paths,
        },
    )
    _run_build_scripts(
        config.post_build,
        "post-build",
        config,
        build_dir=build_dir,
        target=selected_target,
        output=result_path,
        toolchain=profile.name,
    )
    return result_path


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
