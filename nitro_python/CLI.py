"""Command line interface for the Nitro compiler."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from . import Codegen, __version__
from . import ModuleLoader
from .Terminal import Terminal

VERSION = __version__


@dataclass(frozen=True)
class Arguments:
    sources: tuple[str, ...]
    emit_object: bool
    entry_name: str | None
    color: str
    verbose: bool
    quiet: bool
    optimization: int
    optimization_requested: bool
    target_triple: str | None
    output: str | None
    library_mode: bool
    env: dict[str, str]


class _OptimizationAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None) -> None:
        level = self.const if self.nargs == 0 else values
        setattr(namespace, self.dest, level)
        namespace.optimization_requested = True


def _object_output_path(output: str | None, roots: tuple[Path, ...]) -> Path:
    if output is not None:
        return Path(output)
    if len(roots) == 1:
        return roots[0].with_suffix(".o")
    return Path.cwd() / "nitro_program.o"


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nitro",
        description=(
            "Compile Nitro source modules and their imported dependencies to LLVM IR "
            "or a native object file."
        ),
        epilog=(
            "Examples:\n"
            "  nitro program.nitro\n"
            "  nitro --entry test program.nitro\n"
            "  nitro -c -O2 --entry test -o program.o program.nitro\n"
            "  nitro -c -l -o library.o library.nitro"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "sources",
        metavar="SOURCE",
        nargs="+",
        help=(
            "root .nitro source file(s); imported sibling modules are loaded "
            "automatically"
        ),
    )
    parser.set_defaults(optimization=0, optimization_requested=False)
    parser.add_argument(
        "-c",
        "--emit-object",
        action="store_true",
        help="write a native object file instead of printing LLVM IR",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        help=(
            "object output path (requires -c; default: source.o for one root, "
            "nitro_program.o for several)"
        ),
    )
    parser.add_argument(
        "--target",
        "--target-triple",
        dest="target_triple",
        metavar="TRIPLE",
        help="LLVM target triple (applies to printed IR and object output)",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="NAME=TYPE:VALUE",
        help="provide a typed compile-time value for $env (repeatable)",
    )
    parser.add_argument(
        "-O",
        dest="optimization",
        action=_OptimizationAction,
        nargs=0,
        const=2,
        default=argparse.SUPPRESS,
        help="optimize native object output at level 2 (or use -O0 through -O3)",
    )
    parser.add_argument(
        "--opt-level",
        dest="optimization",
        action=_OptimizationAction,
        choices=(0, 1, 2, 3),
        type=int,
        metavar="LEVEL",
        default=argparse.SUPPRESS,
        help="set native object optimization level (0-3)",
    )
    for level in range(4):
        parser.add_argument(
            f"-O{level}",
            dest="optimization",
            action=_OptimizationAction,
            nargs=0,
            const=level,
            default=argparse.SUPPRESS,
            help=argparse.SUPPRESS,
        )
    parser.add_argument(
        "-l",
        "--library",
        dest="library_mode",
        action="store_true",
        help="compile as a library and ignore entry points",
    )
    parser.add_argument(
        "--entry",
        metavar="NAME",
        help="select the entry point to compile (ignored with -l)",
    )
    parser.add_argument(
        "--color",
        choices=("auto", "always", "never"),
        default="auto",
        help="control colored status messages (default: auto)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="show compilation progress"
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="show only errors")
    parser.add_argument(
        "--version", action="version", version=f"Nitro Compiler {VERSION}"
    )
    return parser


def _parse_arguments(argv: Sequence[str] | None) -> Arguments:
    namespace = _argument_parser().parse_args(argv)
    if namespace.verbose and namespace.quiet:
        raise ValueError("--verbose and --quiet cannot be used together")
    if namespace.entry == "":
        raise ValueError("entry name cannot be empty")
    if namespace.output and not namespace.emit_object:
        raise ValueError("--output requires --emit-object (-c)")
    if namespace.optimization_requested and not namespace.emit_object:
        raise ValueError("optimization flags require --emit-object (-c)")
    env: dict[str, str] = {}
    for binding in namespace.env:
        name, separator, typed_value = binding.partition("=")
        if not separator or not name or not typed_value:
            raise ValueError(
                f"invalid --env value {binding!r}; expected NAME=TYPE:VALUE"
            )
        quote_positions = [
            position
            for quote in ('"', "'")
            if (position := typed_value.find(quote)) >= 0
        ]
        if quote_positions:
            value_separator = typed_value.rfind(":", 0, min(quote_positions))
        else:
            value_separator = typed_value.rfind(":")
        if value_separator <= 0 or value_separator == len(typed_value) - 1:
            raise ValueError(
                f"invalid --env value {binding!r}; expected NAME=TYPE:VALUE"
            )
        if name in env:
            raise ValueError(f"duplicate --env value for {name!r}")
        env[name] = typed_value
    return Arguments(
        sources=tuple(namespace.sources),
        emit_object=namespace.emit_object,
        entry_name=namespace.entry,
        color=namespace.color,
        verbose=namespace.verbose,
        quiet=namespace.quiet,
        optimization=namespace.optimization,
        optimization_requested=namespace.optimization_requested,
        target_triple=namespace.target_triple,
        output=namespace.output,
        library_mode=namespace.library_mode,
        env=env,
    )


def _compile_sources(arguments: Arguments, terminal: Terminal) -> bool:
    programs = {}
    try:
        programs, roots = ModuleLoader.load_modules(arguments.sources)
        if arguments.verbose and not arguments.quiet:
            for module_name in programs:
                terminal.info(f"loading module {module_name}")
        module = Codegen.compile_programs(
            programs,
            entry_name=arguments.entry_name,
            library_mode=arguments.library_mode,
            target_triple=arguments.target_triple,
            env=arguments.env,
            warning_handler=terminal.warning,
        )
        if arguments.output:
            module.name = Path(arguments.output).stem
        if arguments.target_triple:
            module.triple = arguments.target_triple
        Codegen.verify_module(module)
        if arguments.emit_object:
            object_path = _object_output_path(arguments.output, roots)
            object_path.write_bytes(
                Codegen.compile_module(
                    module,
                    target_triple=arguments.target_triple,
                    optimization=arguments.optimization,
                )
            )
            if not arguments.quiet:
                terminal.success(f"wrote {object_path}")
        elif not arguments.quiet:
            print(module)
    except ModuleLoader.SourceLoadError as error:
        terminal.error(str(error))
        return False
    except Codegen.CodegenError as error:
        if error.source_path is not None:
            terminal.error(f"code generation error: {error}")
        else:
            module_list = ", ".join(programs) or ", ".join(
                Path(path).stem for path in arguments.sources
            )
            terminal.error(f"{module_list}: code generation error: {error}")
        return False
    except OSError as error:
        terminal.error(f"cannot write output: {error}")
        return False
    return True


def run(argv: Sequence[str] | None = None) -> int:
    try:
        arguments = _parse_arguments(argv)
    except ValueError as error:
        Terminal().error(str(error))
        return 2
    terminal = Terminal(color=arguments.color)
    if _compile_sources(arguments, terminal):
        if arguments.verbose and not arguments.quiet:
            terminal.success(f"compiled {len(arguments.sources)} root source file(s)")
        return 0
    return 1
