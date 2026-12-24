"""Command line interface for the Nitro compiler."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Sequence

from . import Codegen, Lexer, Parser, __version__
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


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nitro",
        description="Compile Nitro source files to LLVM IR or native object files.",
        epilog="Examples: nitro program.nitro | nitro --emit-object --entry test program.nitro",
    )
    parser.add_argument("sources", metavar="SOURCE", nargs="+", help=".nitro source file(s)")
    parser.add_argument("-c", "--emit-object", action="store_true", help="write native object files")
    parser.add_argument("--entry", metavar="NAME", help="select the entry point to compile")
    parser.add_argument("--color", choices=("auto", "always", "never"), default="auto",
                        help="control colored status messages (default: auto)")
    parser.add_argument("-v", "--verbose", action="store_true", help="show compilation progress")
    parser.add_argument("-q", "--quiet", action="store_true", help="show only errors")
    parser.add_argument("--version", action="version", version=f"Nitro Compiler {VERSION}")
    return parser


def _parse_arguments(argv: Sequence[str] | None) -> Arguments:
    namespace = _argument_parser().parse_args(argv)
    if namespace.verbose and namespace.quiet:
        raise ValueError("--verbose and --quiet cannot be used together")
    if namespace.entry == "":
        raise ValueError("entry name cannot be empty")
    return Arguments(tuple(namespace.sources), namespace.emit_object, namespace.entry,
                     namespace.color, namespace.verbose, namespace.quiet)


def _compile_source(path: str, arguments: Arguments, terminal: Terminal) -> bool:
    if not os.path.isfile(path):
        terminal.error(f"source file does not exist: {path}")
        return False
    if os.path.splitext(path)[1].lower() != ".nitro":
        terminal.error(f"source file must use the .nitro extension: {path}")
        return False
    try:
        with open(path, "r", encoding="utf-8") as source_file:
            source = source_file.read()
    except OSError as error:
        terminal.error(f"cannot read {path}: {error}")
        return False

    if arguments.verbose and not arguments.quiet:
        terminal.info(f"compiling {path}")
    try:
        module = Codegen.compile_source(source, module_name=os.path.basename(path),
                                        entry_name=arguments.entry_name)
        Codegen.verify_module(module)
        if arguments.emit_object:
            object_path = os.path.splitext(path)[0] + ".o"
            with open(object_path, "wb") as object_file:
                object_file.write(Codegen.compile_module(module))
            if not arguments.quiet:
                terminal.success(f"wrote {object_path}")
        elif not arguments.quiet:
            print(module)
    except Parser.ParseError as error:
        terminal.error(f"parse error: {error}")
        return False
    except Lexer.LexerError as error:
        terminal.error(f"lexical error: {error}")
        return False
    except Codegen.CodegenError as error:
        terminal.error(f"code generation error: {error}")
        return False
    except OSError as error:
        terminal.error(f"cannot write output for {path}: {error}")
        return False
    return True


def run(argv: Sequence[str] | None = None) -> int:
    try:
        arguments = _parse_arguments(argv)
    except ValueError as error:
        Terminal().error(str(error))
        return 2
    terminal = Terminal(color=arguments.color)
    results = [_compile_source(path, arguments, terminal) for path in arguments.sources]
    if all(results):
        if arguments.verbose and not arguments.quiet:
            terminal.success(f"compiled {len(results)} source file(s)")
        return 0
    terminal.error(f"compilation failed for {sum(not result for result in results)} source file(s)")
    return 1
