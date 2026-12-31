"""Public code-generation API and compiler orchestration."""

from __future__ import annotations

from typing import Callable, Mapping

from llvmlite import ir

from . import Backend
from .codegen_common import *
from .compiletime_codegen import CompileTimeMixin
from .declaration_codegen import DeclarationMixin
from .expression_codegen import ExpressionMixin
from .statement_codegen import StatementMixin


class CodeGenerator(
    CompileTimeMixin, DeclarationMixin, StatementMixin, ExpressionMixin
):
    def __init__(
        self,
        module_name: str = "nitro",
        target_triple: str | None = None,
        env: Mapping[str, tuple[str, str] | str] | None = None,
        warning_handler: Callable[[str], None] | None = None,
    ) -> None:
        self.module = ir.Module(name=module_name)
        self.target_triple = target_triple or Backend.default_target_triple()
        if target_triple:
            self.module.triple = target_triple
        self._target_data = None
        self._env_definitions = dict(env or {})
        self._env_values: dict[str, tuple[TypeSpec, Expression]] = {}
        self._warning_handler = warning_handler
        self._handled_macro_warnings: set[int] = set()
        self._current_module_path: tuple[str, ...] = ()
        self._source_programs: dict[str, Program] = {}
        self.builder: ir.IRBuilder | None = None
        self.variables: dict[str, tuple[ir.Value, ir.Type, bool, TypeSpec]] = {}
        self._scopes: list[set[str]] = []
        self._string_index = 0
        self._loop_targets: list[tuple[ir.Block, ir.Block]] = []
        self.functions: dict[str, FunctionSymbol] = {}
        self.generic_functions: dict[
            str, tuple[tuple[str, ...], FunctionDeclaration]
        ] = {}
        self._current_return_type: TypeSpec | None = None
        self._aggregate_infos: dict[str, AggregateInfo] = {}
        self._inline_aggregate_infos: dict[int, AggregateInfo] = {}
        self._aggregate_infos_by_ir_type: dict[int, AggregateInfo] = {}
        self._enum_values: dict[str, tuple[ir.Constant, str]] = {}
        self._anonymous_llvm_type_index = 0
        self._diagnostic_module: str | None = None
        self._visible_variables_cache: dict[
            tuple[str, ...], dict[str, tuple[ir.Value, ir.Type, bool, TypeSpec]]
        ] = {}
        self._visible_functions_cache: dict[
            tuple[str, ...], dict[str, FunctionSymbol]
        ] = {}
        self._visible_generic_functions_cache: dict[
            tuple[str, ...], dict[str, tuple[tuple[str, ...], FunctionDeclaration]]
        ] = {}
        self._function_body_queue: Callable[[FunctionSymbol], None] | None = None
        self._operator_directives: dict[tuple[TOKEN_TYPE, str, str], FunctionSymbol] = (
            {}
        )

    def generate(
        self, node: Expression | Program, entry_name: str | None = None
    ) -> ir.Module:
        if isinstance(node, Program):
            source_module_name = Path(self.module.name).stem
            return self.generate_sources({source_module_name: node}, entry_name)

        self._current_module_path = (Path(self.module.name).stem,)
        result_info = self._infer_expression_type(node)
        if result_info is not None:
            result_type = result_info[0]
        else:
            result_type = (
                ir.DoubleType() if self._expression_is_float(node) else ir.IntType(64)
            )
        function = ir.Function(
            self.module, ir.FunctionType(result_type, ()), name="nitro_expr"
        )
        self.builder = ir.IRBuilder(function.append_basic_block(name="entry"))
        value, is_float = self._emit_expression(node)
        if isinstance(result_type, ir.DoubleType) and not is_float:
            value = self.builder.sitofp(value, ir.DoubleType())
        self.builder.ret(value)
        return self.module

    def generate_sources(
        self,
        programs: dict[str, Program],
        entry_name: str | None = None,
        library_mode: bool = False,
    ) -> ir.Module:
        """Compile a dependency set of file modules into one LLVM module."""
        self._source_programs = programs
        self._global_symbols: dict[tuple[str, ...], GlobalSymbol] = {}
        self._module_infos: dict[tuple[str, ...], ModuleInfo] = {}
        self._module_imports: dict[tuple[str, ...], list[ImportDeclaration]] = {}
        self._static_globals: set[tuple[str, ...]] = set()
        self._function_symbols: dict[tuple[str, ...], FunctionSymbol] = {}
        self.generic_functions = {}
        self._generic_function_templates: dict[tuple[str, ...], FunctionDeclaration] = (
            {}
        )
        self._generic_function_variants: dict[
            tuple[tuple[str, ...], tuple[TypeSpec, ...]], FunctionSymbol
        ] = {}
        self._emitted_function_ids: set[int] = set()
        self._foreign_functions: dict[str, tuple[ir.FunctionType, ir.Function]] = {}
        self._exposures: list[tuple[tuple[str, ...], ExposeDeclaration]] = []
        self._foreign_globals: dict[
            str, tuple[ir.Type, int | None, ir.GlobalVariable]
        ] = {}
        self._aggregate_infos = {}
        self._generic_aggregate_variants: dict[
            tuple[tuple[str, ...], tuple[TypeSpec, ...]], AggregateInfo
        ] = {}
        self._inline_aggregate_infos = {}
        self._aggregate_infos_by_ir_type = {}
        self._enum_values = {}
        self._anonymous_llvm_type_index = 0
        self._operator_directives = {}
        self._visible_variables_cache = {}
        self._visible_functions_cache = {}
        self._visible_generic_functions_cache = {}
        self._function_body_queue = None

        for name, program in programs.items():
            if _MODULE_NAME.fullmatch(name) is None:
                raise CodegenError(f"invalid module name: {name!r}")
            root = (name,)
            self._module_infos[root] = ModuleInfo(root, True)

        for name, program in programs.items():
            try:
                self._register_aggregate_declarations(
                    (name,), program.statements or program.declarations
                )
            except CodegenError as error:
                if error.source_path is None and program.source_path is not None:
                    raise CodegenError(error.message, program.source_path) from error
                raise
        for info in tuple(self._aggregate_infos.values()):
            if not info.generic_parameters:
                self._complete_aggregate(info)

        for name, program in programs.items():
            root = (name,)
            try:
                self._register_module_contents(
                    root, program.statements or program.declarations
                )
            except CodegenError as error:
                if error.source_path is None and program.source_path is not None:
                    raise CodegenError(error.message, program.source_path) from error
                raise

        self._validate_inline_recursion()

        external_names = set(self._foreign_globals) | set(self._foreign_functions)
        exposed_paths: set[tuple[str, ...]] = set()
        for module_path, exposure in self._exposures:
            symbol_path = (*module_path, exposure.local_name)
            exposed_key = (
                *symbol_path,
                *(self._type_key(item) for item in exposure.type_arguments),
            )
            if exposed_key in exposed_paths:
                raise CodegenError(
                    f"symbol {'.'.join(symbol_path)!r} is exposed more than once"
                )
            exposed_paths.add(exposed_key)
            symbol = self._global_symbols.get(symbol_path)
            function_symbol = self._function_symbols.get(symbol_path)
            if exposure.type_arguments:
                template = self._generic_function_templates.get(symbol_path)
                if template is None:
                    raise CodegenError(
                        f"unknown generic function {'.'.join(symbol_path)!r}"
                    )
                function_symbol = self._instantiate_generic_function(
                    symbol_path, template, exposure.type_arguments
                )
            elif symbol_path in self._generic_function_templates:
                raise CodegenError("exposing a generic function requires a variant")
            if symbol is None and function_symbol is None:
                raise CodegenError(f"unknown expose target {'.'.join(symbol_path)!r}")
            if exposure.external_name in external_names:
                raise CodegenError(
                    f"external symbol name {exposure.external_name!r} is already in use"
                )
            target_value = (
                symbol.pointer if symbol is not None else function_symbol.function
            )
            existing_value = self.module.globals.get(exposure.external_name)
            if existing_value is not None and existing_value is not target_value:
                raise CodegenError(
                    f"external symbol name {exposure.external_name!r} conflicts with another symbol"
                )
            external_names.add(exposure.external_name)
            if symbol is not None:
                if not isinstance(symbol.declaration, VariableDeclaration):
                    raise CodegenError("a foreign variable cannot be exposed again")
                symbol.pointer.name = exposure.external_name
                symbol.pointer.linkage = "external"
            else:
                if not isinstance(function_symbol.declaration, FunctionDeclaration):
                    raise CodegenError("a foreign function cannot be exposed again")
                function_symbol.function.name = exposure.external_name
                function_symbol.function.linkage = "external"

        for path, symbol in self._global_symbols.items():
            if isinstance(symbol.declaration, ForeignDeclaration):
                continue
            spec = symbol.spec
            previous_module = self._current_module_path
            self._current_module_path = path[:-1]
            try:
                value = self._constant_initializer(
                    symbol.declaration.initializer, symbol.value_type, spec
                )
            finally:
                self._current_module_path = previous_module
            if value is not None:
                symbol.pointer.initializer = value
                self._static_globals.add(path)
            elif spec.is_const:
                raise CodegenError(
                    f"const module variable {'.'.join(path)!r} needs a constant initializer"
                )

        entries = [
            (module_name, entry)
            for module_name, program in programs.items()
            for entry in program.entries
        ]
        selected: tuple[str, EntryPoint] | None = None
        if library_mode:
            selected = None
        elif entry_name is not None:
            matches = [
                (module_name, entry)
                for module_name, entry in entries
                if entry.name == entry_name
            ]
            if not matches:
                available = ", ".join(entry.name for _, entry in entries) or "none"
                raise CodegenError(
                    f"entry {entry_name!r} does not exist; available entries: {available}"
                )
            if len(matches) != 1:
                raise CodegenError(f"entry {entry_name!r} is declared more than once")
            selected = matches[0]
        elif entries:
            if len(entries) > 1:
                available = ", ".join(entry.name for _, entry in entries)
                raise CodegenError(
                    f"an entry name is required; available entries: {available}"
                )
            raise CodegenError(
                "an entry name is required when compiling a program with entries"
            )

        if selected is not None:
            function_name = selected[1].name
            if function_name in external_names or function_name in self.module.globals:
                raise CodegenError(
                    f"entry symbol {function_name!r} conflicts with another external symbol"
                )
            function = ir.Function(
                self.module, ir.FunctionType(ir.VoidType(), ()), name=function_name
            )
            self.builder = ir.IRBuilder(function.append_basic_block(name="entry"))

            for module_name, program in programs.items():
                root = (module_name,)
                self._diagnostic_module = module_name
                self.variables = self._visible_variables(root)
                self.functions = self._visible_functions(root)
                self.generic_functions = self._visible_generic_functions(root)
                self._emit_module_initializers(
                    root, program.statements or program.declarations
                )

            for module_name, program in programs.items():
                root = (module_name,)
                self.variables = self._visible_variables(root)
                self.functions = self._visible_functions(root)
                self.generic_functions = self._visible_generic_functions(root)
                self._emit_runtime_statements(
                    root, program.statements or program.declarations
                )

            module_name, entry = selected
            self._diagnostic_module = module_name
            self._current_module_path = (module_name,)
            self.variables = self._visible_variables((module_name,))
            self.functions = self._visible_functions((module_name,))
            self.generic_functions = self._visible_generic_functions((module_name,))
            self._emit_statements(entry.statements)
            self.builder.ret_void()
        self._emit_function_bodies()
        return self.module


def generate_module(
    node: Expression | Program,
    module_name: str = "nitro",
    entry_name: str | None = None,
    target_triple: str | None = None,
    env: Mapping[str, tuple[str, str] | str] | None = None,
) -> ir.Module:
    return CodeGenerator(module_name, target_triple, env).generate(node, entry_name)


def compile_source(
    source: str,
    module_name: str = "nitro",
    entry_name: str | None = None,
    target_triple: str | None = None,
    env: Mapping[str, tuple[str, str] | str] | None = None,
    warning_handler: Callable[[str], None] | None = None,
) -> ir.Module:
    tokens = Lexer(source).tokenize()
    node = Parser(tokens).parse()
    if isinstance(node, Program):
        source_module_name = Path(module_name).stem
        return CodeGenerator(
            module_name, target_triple, env, warning_handler
        ).generate_sources({source_module_name: node}, entry_name)
    return generate_module(node, module_name, entry_name, target_triple, env)


def compile_sources(
    sources: dict[str, str],
    module_name: str = "nitro_program",
    entry_name: str | None = None,
    library_mode: bool = False,
    target_triple: str | None = None,
    env: Mapping[str, tuple[str, str] | str] | None = None,
    warning_handler: Callable[[str], None] | None = None,
) -> ir.Module:
    programs = {
        name: Parser(Lexer(source).tokenize()).parse()
        for name, source in sources.items()
    }
    return compile_programs(
        programs,
        module_name=module_name,
        entry_name=entry_name,
        library_mode=library_mode,
        target_triple=target_triple,
        env=env,
        warning_handler=warning_handler,
    )


def compile_programs(
    programs: dict[str, Program],
    module_name: str = "nitro_program",
    entry_name: str | None = None,
    library_mode: bool = False,
    target_triple: str | None = None,
    env: Mapping[str, tuple[str, str] | str] | None = None,
    warning_handler: Callable[[str], None] | None = None,
) -> ir.Module:
    """Generate IR from already-parsed source modules without parsing again."""
    if any(not isinstance(program, Program) for program in programs.values()):
        raise CodegenError("each source file must contain a Nitro module program")
    return CodeGenerator(
        module_name,
        target_triple=target_triple,
        env=env,
        warning_handler=warning_handler,
    ).generate_sources(programs, entry_name, library_mode)


def verify_module(module: ir.Module):
    try:
        return Backend.verify_module(module)
    except Backend.BackendError as error:
        raise CodegenError(str(error)) from error


def compile_module(
    module: ir.Module, target_triple: str | None = None, optimization: int = 0
) -> bytes:
    try:
        return Backend.compile_module(module, target_triple, optimization)
    except Backend.BackendError as error:
        raise CodegenError(str(error)) from error
