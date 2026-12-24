"""Command line interface for the Nitro compiler."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from . import Codegen, Lexer, Parser, __version__
from .AST import IfStatement, ImportDeclaration, ModuleDeclaration, Program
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
    target_triple: str | None
    output: str | None
    library_mode: bool


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nitro",
        description=("Compile Nitro source modules and their imported dependencies to one "
                     "LLVM module or native object file."),
        epilog="Examples: nitro program.nitro | nitro --emit-object --entry test program.nitro",
    )
    parser.add_argument("sources", metavar="SOURCE", nargs="+",
                        help="root .nitro source file(s); imported sibling modules are loaded automatically")
    parser.add_argument("-c", "--emit-object", action="store_true", help="write native object files")
    parser.add_argument("-o", "--output", metavar="FILE", help="object output path (requires -c)")
    parser.add_argument("--target", "--target-triple", dest="target_triple", metavar="TRIPLE",
                        help="LLVM target triple for native object generation")
    parser.add_argument("-O", dest="optimization", action="store_const", const=2,
                        default=0, help="optimize generated code at level 2")
    parser.add_argument("--opt-level", dest="optimization", choices=(0, 1, 2, 3),
                        type=int, metavar="LEVEL", help="set optimization level (0-3)")
    for level in range(4):
        parser.add_argument(f"-O{level}", dest="optimization", action="store_const",
                            const=level, help=argparse.SUPPRESS)
    parser.add_argument("-l", "--library", dest="library_mode", action="store_true",
                        help="compile as a library and ignore entry points")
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
    if namespace.output and not namespace.emit_object:
        raise ValueError("--output requires --emit-object (-c)")
    return Arguments(tuple(namespace.sources), namespace.emit_object, namespace.entry,
                     namespace.color, namespace.verbose, namespace.quiet,
                     namespace.optimization, namespace.target_triple,
                     namespace.output, namespace.library_mode)


class SourceLoadError(Exception):
    pass


def _source_imports(program: Program) -> tuple[ImportDeclaration, ...]:
    imports: list[ImportDeclaration] = []

    def visit(statements) -> None:
        for statement in statements:
            if isinstance(statement, ImportDeclaration):
                imports.append(statement)
            elif isinstance(statement, ModuleDeclaration):
                visit(statement.statements)
            elif isinstance(statement, IfStatement):
                for _, block in statement.branches:
                    visit(block.statements)
                if statement.else_block is not None:
                    visit(statement.else_block.statements)

    visit(program.statements or program.declarations)
    for entry in program.entries:
        visit(entry.statements)
    return tuple(imports)


def _load_modules(paths: tuple[str, ...]) -> tuple[dict[str, str], tuple[Path, ...]]:
    loaded: dict[str, str] = {}
    loaded_paths: dict[str, Path] = {}
    ordered: dict[str, str] = {}
    visiting: set[str] = set()
    roots: list[Path] = []

    def load(path: Path) -> None:
        if not path.is_file():
            raise SourceLoadError(f"source file does not exist: {path}")
        if path.suffix.lower() != ".nitro":
            raise SourceLoadError(f"source file must use the .nitro extension: {path}")
        module_name = path.stem
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", module_name) is None:
            raise SourceLoadError(f"invalid module name {module_name!r} from file {path.name!r}")

        resolved = path.resolve()
        previous = loaded_paths.get(module_name)
        if previous is not None:
            if previous != resolved:
                raise SourceLoadError(
                    f"multiple source files define module {module_name!r}: {previous} and {resolved}"
                )
            return
        try:
            source = resolved.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            raise SourceLoadError(f"cannot read {path}: {error}") from error

        try:
            parsed = Parser.Parser(Lexer.Lexer(source).tokenize()).parse()
        except (Lexer.LexerError, Parser.ParseError) as error:
            token = error.token
            line = source.count("\n", 0, token.pos) + 1
            line_start = source.rfind("\n", 0, token.pos) + 1
            column = token.pos - line_start + 1
            kind = "lexical error" if isinstance(error, Lexer.LexerError) else "parse error"
            detail = getattr(error, "message", str(error))
            raise SourceLoadError(f"{resolved}:{line}:{column}: {kind}: {detail}") from error
        if not isinstance(parsed, Program):
            raise SourceLoadError(f"source file {path} does not contain a Nitro module program")

        loaded[module_name] = source
        loaded_paths[module_name] = resolved
        visiting.add(module_name)
        for import_declaration in _source_imports(parsed):
            dependency_name = import_declaration.path[0]
            if dependency_name in visiting:
                continue
            dependency_path = resolved.parent / f"{dependency_name}.nitro"
            load(dependency_path)
        visiting.remove(module_name)
        ordered[module_name] = source

    for source_path in paths:
        root = Path(source_path)
        resolved_root = root.resolve()
        roots.append(resolved_root)
        load(root)
    return ordered, tuple(roots)


def _compile_sources(arguments: Arguments, terminal: Terminal) -> bool:
    sources: dict[str, str] = {}
    try:
        sources, roots = _load_modules(arguments.sources)
        if arguments.verbose and not arguments.quiet:
            for module_name in sources:
                terminal.info(f"loading module {module_name}")
        module = Codegen.compile_sources(
            sources, entry_name=arguments.entry_name,
            library_mode=arguments.library_mode,
        )
        if arguments.output:
            module.name = Path(arguments.output).stem
        if arguments.target_triple:
            module.triple = arguments.target_triple
        Codegen.verify_module(module)
        if arguments.emit_object:
            object_path = (Path(arguments.output) if arguments.output else
                           roots[0].with_suffix(".o") if len(roots) == 1 else
                           Path.cwd() / "nitro_program.o")
            object_path.write_bytes(Codegen.compile_module(
                module, target_triple=arguments.target_triple,
                optimization=arguments.optimization,
            ))
            if not arguments.quiet:
                terminal.success(f"wrote {object_path}")
        elif not arguments.quiet:
            print(module)
    except SourceLoadError as error:
        terminal.error(str(error))
        return False
    except Codegen.CodegenError as error:
        module_list = ", ".join(sources) or ", ".join(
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
