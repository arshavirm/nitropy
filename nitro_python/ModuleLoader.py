"""Load and parse source-file modules and their imports."""

from __future__ import annotations

import re
from pathlib import Path

from .AST import (
    BlockStatement,
    ForStatement,
    IfStatement,
    ImportDeclaration,
    LoopStatement,
    MatchStatement,
    ModuleDeclaration,
    Program,
    WhileStatement,
)
from .Lexer import Lexer, LexerError
from .Parser import ParseError, Parser

_MODULE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


class SourceLoadError(Exception):
    """Raised when a source file or one of its imports cannot be loaded."""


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
            elif isinstance(statement, MatchStatement):
                for _, block in statement.cases:
                    visit(block.statements)
                for _, block in statement.else_if_branches:
                    visit(block.statements)
                if statement.else_block is not None:
                    visit(statement.else_block.statements)
            elif isinstance(statement, ForStatement):
                visit((statement.body,))
            elif isinstance(statement, (WhileStatement, LoopStatement)):
                visit(statement.body.statements)
            elif isinstance(statement, BlockStatement):
                visit(statement.block.statements)

    visit(program.statements or program.declarations)
    for entry in program.entries:
        visit(entry.statements)
    return tuple(imports)


def _parse_source(path: Path, source: str) -> Program:
    try:
        parser = Parser(Lexer(source).tokenize(), source_text=source)
        parsed = parser.parse()
    except (LexerError, ParseError) as error:
        token = error.token
        line = source.count("\n", 0, token.pos) + 1
        line_start = source.rfind("\n", 0, token.pos) + 1
        column = token.pos - line_start + 1
        kind = "lexical error" if isinstance(error, LexerError) else "parse error"
        detail = getattr(error, "message", str(error))
        lines = source.splitlines()
        source_line = lines[line - 1] if line <= len(lines) else ""
        pointer = " " * max(column - 1, 0) + "^"
        raise SourceLoadError(
            f"{path}:{line}:{column}: {kind}: {detail}\n" f"{source_line}\n{pointer}"
        ) from error
    if not isinstance(parsed, Program):
        raise SourceLoadError(f"{path}: source file does not contain a Nitro program")
    return Program(
        parsed.declarations,
        parsed.entries,
        parsed.statements,
        str(path),
        source,
        parser.source_positions,
    )


def load_modules(
    paths: tuple[str, ...], search_paths: tuple[str | Path, ...] = ()
) -> tuple[dict[str, Program], tuple[Path, ...]]:
    """Load roots and recursively resolve sibling or dependency modules."""
    programs: dict[str, Program] = {}
    loaded_paths: dict[str, Path] = {}
    ordered: dict[str, Program] = {}
    visiting: set[str] = set()
    roots: list[Path] = []
    module_search_paths = tuple(Path(path).resolve() for path in search_paths)

    def resolve_import(importer: Path, module_name: str) -> Path:
        sibling = importer.parent / f"{module_name}.nitro"
        if sibling.is_file():
            return sibling
        candidates: list[Path] = []
        for search_root in module_search_paths:
            candidate = search_root / f"{module_name}.nitro"
            if candidate.is_file() and candidate.resolve() not in candidates:
                candidates.append(candidate.resolve())
        if not candidates:
            searched = ", ".join(
                str(path) for path in (importer.parent, *module_search_paths)
            )
            raise SourceLoadError(
                f"{importer}: cannot resolve imported module {module_name!r}; "
                f"searched: {searched}"
            )
        if len(candidates) > 1:
            choices = ", ".join(str(path) for path in candidates)
            raise SourceLoadError(
                f"{importer}: imported module {module_name!r} is ambiguous: {choices}"
            )
        return candidates[0]

    def load(path: Path) -> None:
        if not path.is_file():
            raise SourceLoadError(f"source file does not exist: {path}")
        if path.suffix.lower() != ".nitro":
            raise SourceLoadError(f"source file must use the .nitro extension: {path}")
        module_name = path.stem
        if _MODULE_NAME.fullmatch(module_name) is None:
            raise SourceLoadError(
                f"invalid module name {module_name!r} from file {path.name!r}"
            )

        resolved = path.resolve()
        previous = loaded_paths.get(module_name)
        if previous is not None:
            if previous != resolved:
                raise SourceLoadError(
                    f"multiple source files define module {module_name!r}: "
                    f"{previous} and {resolved}"
                )
            return

        try:
            source = resolved.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            raise SourceLoadError(f"cannot read {path}: {error}") from error
        program = _parse_source(resolved, source)
        programs[module_name] = program
        loaded_paths[module_name] = resolved
        visiting.add(module_name)

        for declaration in _source_imports(program):
            dependency_name = declaration.path[0]
            if dependency_name not in visiting:
                load(resolve_import(resolved, dependency_name))

        visiting.remove(module_name)
        ordered[module_name] = program

    for source_path in paths:
        root = Path(source_path).resolve()
        roots.append(root)
        load(root)

    return ordered, tuple(roots)
