"""Focused code-generation methods for Nitro declarations."""

from __future__ import annotations

from collections import deque

from ._codegen_common import *


class DeclarationMixin:
    def _register_module_contents(
        self, module_path: tuple[str, ...], statements: tuple[Statement, ...]
    ) -> None:
        self._module_imports.setdefault(module_path, [])
        for statement in statements:
            if isinstance(statement, DefineMacro):
                self._register_module_contents(
                    module_path, self._define_statements(statement, module_path)
                )
            elif isinstance(statement, MessageMacro):
                self._handle_message_macro(statement, module_path)
            elif isinstance(statement, OperatorDirective):
                self._register_operator_directive(module_path, statement)
            elif isinstance(statement, ImportDeclaration):
                self._module_imports[module_path].append(statement)
            elif isinstance(statement, VariableDeclaration):
                symbol_path = (*module_path, statement.name)
                if (
                    symbol_path in self._global_symbols
                    or symbol_path in self._function_symbols
                    or symbol_path in self._generic_function_templates
                ):
                    raise CodegenError(
                        f"duplicate module symbol: {'.'.join(symbol_path)}"
                    )
                spec = self._effective_global_spec(statement)
                if spec.is_const and statement.initializer is None:
                    raise CodegenError(
                        f"const variable {statement.name!r} needs an initializer"
                    )
                value_type = self._value_type(spec)
                pointer = ir.GlobalVariable(
                    self.module, value_type, name=self._mangle(symbol_path)
                )
                pointer.linkage = "linkonce_odr" if statement.exported else "internal"
                pointer.global_constant = spec.is_const
                if spec.alignment is not None:
                    pointer.align = spec.alignment
                pointer.initializer = ir.Constant(value_type, None)
                self._global_symbols[symbol_path] = _GlobalSymbol(
                    symbol_path, statement, spec, pointer, value_type
                )
            elif isinstance(statement, ForeignDeclaration):
                symbol_path = (*module_path, statement.name)
                if (
                    symbol_path in self._global_symbols
                    or symbol_path in self._function_symbols
                    or symbol_path in self._generic_function_templates
                ):
                    raise CodegenError(
                        f"duplicate module symbol: {'.'.join(symbol_path)}"
                    )
                spec = statement.type_spec
                if spec.is_function:
                    if statement.name in self._foreign_globals:
                        raise CodegenError(
                            f"foreign symbol {statement.name!r} is declared as both a variable and a function"
                        )
                    signature = self._function_type(
                        spec.function_return, spec.function_parameters
                    )
                    existing_function = self._foreign_functions.get(statement.name)
                    if existing_function is not None:
                        previous_type, function = existing_function
                        if previous_type != signature:
                            raise CodegenError(
                                f"conflicting declarations for foreign function {statement.name!r}"
                            )
                    else:
                        function = ir.Function(
                            self.module, signature, name=statement.name
                        )
                        self._foreign_functions[statement.name] = (signature, function)
                    self._function_symbols[symbol_path] = _FunctionSymbol(
                        symbol_path,
                        statement,
                        function,
                        spec.function_return,
                        spec.function_parameters,
                    )
                    continue
                if spec.is_array and spec.array_size is None:
                    raise CodegenError(
                        "a foreign array declaration needs an explicit size"
                    )
                if statement.name in self._foreign_functions:
                    raise CodegenError(
                        f"foreign symbol {statement.name!r} is declared as both a variable and a function"
                    )
                value_type = self._value_type(spec)
                existing = self._foreign_globals.get(statement.name)
                if existing is not None:
                    previous_type, previous_alignment, pointer = existing
                    if (
                        previous_type != value_type
                        or previous_alignment != spec.alignment
                    ):
                        raise CodegenError(
                            f"conflicting declarations for foreign symbol {statement.name!r}"
                        )
                else:
                    pointer = ir.GlobalVariable(
                        self.module, value_type, name=statement.name
                    )
                    pointer.linkage = "external"
                    pointer.global_constant = spec.is_const
                    if spec.alignment is not None:
                        pointer.align = spec.alignment
                    self._foreign_globals[statement.name] = (
                        value_type,
                        spec.alignment,
                        pointer,
                    )
                self._global_symbols[symbol_path] = _GlobalSymbol(
                    symbol_path, statement, spec, pointer, value_type
                )
            elif isinstance(statement, ExposeDeclaration):
                self._exposures.append((module_path, statement))
            elif isinstance(statement, FunctionDeclaration):
                symbol_path = (*module_path, statement.name)
                if (
                    symbol_path in self._global_symbols
                    or symbol_path in self._function_symbols
                    or symbol_path in self._generic_function_templates
                ):
                    raise CodegenError(
                        f"duplicate module symbol: {'.'.join(symbol_path)}"
                    )
                if statement.generic_parameters:
                    self._generic_function_templates[symbol_path] = statement
                    continue
                parameter_types = tuple(
                    parameter.type_spec for parameter in statement.parameters
                )
                function_type = self._function_type(
                    statement.return_type, parameter_types
                )
                function = ir.Function(
                    self.module, function_type, name=self._mangle(symbol_path)
                )
                if statement.inlined:
                    function.attributes.add("alwaysinline")
                function.linkage = "linkonce_odr" if statement.exported else "internal"
                self._function_symbols[symbol_path] = _FunctionSymbol(
                    symbol_path,
                    statement,
                    function,
                    statement.return_type,
                    parameter_types,
                )
            elif isinstance(statement, ModuleDeclaration):
                child_path = (*module_path, statement.name)
                if child_path in self._module_infos:
                    raise CodegenError(f"duplicate module: {'.'.join(child_path)}")
                self._module_infos[child_path] = _ModuleInfo(
                    child_path, statement.exported
                )
                self._register_module_contents(child_path, statement.statements)

    def _register_operator_directive(
        self, module_path: tuple[str, ...], directive: OperatorDirective
    ) -> None:
        specs = (
            directive.left_type,
            directive.right_type,
            directive.return_type,
        )
        if any(
            spec.pointer_depth or spec.is_array or spec.is_function for spec in specs
        ):
            raise CodegenError(
                "arithmetic directive types cannot be pointers, arrays, or functions"
            )
        if any(spec.name == "void" for spec in specs):
            raise CodegenError("arithmetic directive types cannot be void")

        primitive_names = {
            "i8",
            "u8",
            "i16",
            "u16",
            "i32",
            "u32",
            "i64",
            "u64",
            "i128",
            "u128",
            "f32",
            "f64",
            "bool",
            "isize",
            "usize",
            "void",
        }
        if (
            directive.left_type.name in primitive_names
            and directive.right_type.name in primitive_names
        ):
            raise CodegenError(
                "an arithmetic directive must include at least one custom operand type"
            )

        left_name = self._type_name(directive.left_type)
        right_name = self._type_name(directive.right_type)
        key = (directive.operator, left_name, right_name)
        if key in self._operator_directives:
            raise CodegenError(
                f"duplicate @{directive.operator.name.lower()} directive for "
                f"{left_name} and {right_name}"
            )

        generated_name = f"__nitro_directive_{len(self._operator_directives)}"
        result_declaration = VariableDeclaration(
            directive.return_type, directive.return_name, None
        )
        body = Block(
            (
                result_declaration,
                *directive.body.statements,
                ReturnStatement(Identifier(directive.return_name)),
            )
        )
        function_declaration = FunctionDeclaration(
            directive.return_type,
            generated_name,
            (
                VariableDeclaration(directive.left_type, directive.left_name, None),
                VariableDeclaration(directive.right_type, directive.right_name, None),
            ),
            body,
        )
        self._register_module_contents(module_path, (function_declaration,))
        symbol_path = (*module_path, generated_name)
        self._operator_directives[key] = self._function_symbols[symbol_path]

    def _register_aggregate_declarations(
        self, module_path: tuple[str, ...], statements: tuple[Statement, ...]
    ) -> None:
        for statement in statements:
            if isinstance(statement, DefineMacro):
                self._register_aggregate_declarations(
                    module_path, self._define_statements(statement, module_path)
                )
            elif isinstance(statement, MessageMacro):
                self._handle_message_macro(statement, module_path)
            elif isinstance(statement, ModuleDeclaration):
                self._register_aggregate_declarations(
                    (*module_path, statement.name), statement.statements
                )
            elif isinstance(
                statement, (StructDeclaration, UnionDeclaration, EnumDeclaration)
            ):
                self._register_named_aggregate(module_path, statement)

    def _register_named_aggregate(
        self,
        module_path: tuple[str, ...],
        definition: StructDeclaration | UnionDeclaration | EnumDeclaration,
    ) -> None:
        if definition.name is None:
            return
        name = definition.name
        if name in self._aggregate_infos:
            raise CodegenError(f"duplicate type name: {name}")
        if isinstance(definition, StructDeclaration):
            kind = "struct"
        elif isinstance(definition, UnionDeclaration):
            kind = "union"
        else:
            kind = "enum"
        generic_parameters = getattr(definition, "generic_parameters", ())
        if kind == "enum" or generic_parameters:
            llvm_type = None
            underlying_spec = definition.value_type if kind == "enum" else None
        else:
            llvm_name = self._mangle((*module_path, name))
            llvm_type = self.module.context.get_identified_type(llvm_name)
            underlying_spec = None
        info = _AggregateInfo(
            name,
            kind,
            definition,
            llvm_type,
            (),
            underlying_spec,
            generic_parameters=generic_parameters,
            path=(*module_path, name),
        )
        self._aggregate_infos[name] = info
        if isinstance(definition, (StructDeclaration, UnionDeclaration)):
            for nested in definition.nested_types:
                self._register_named_aggregate(module_path, nested)

    def _inline_aggregate_info(
        self,
        definition: StructDeclaration | UnionDeclaration | EnumDeclaration,
    ) -> _AggregateInfo:
        key = id(definition)
        existing = self._inline_aggregate_infos.get(key)
        if existing is not None:
            self._complete_aggregate(existing)
            return existing
        self._anonymous_llvm_type_index += 1
        name = f"__nitro_inline_{self._anonymous_llvm_type_index}"
        if isinstance(definition, StructDeclaration):
            kind = "struct"
        elif isinstance(definition, UnionDeclaration):
            kind = "union"
        else:
            kind = "enum"
        if kind == "enum":
            llvm_type = None
            underlying_spec = definition.value_type
        else:
            llvm_type = self.module.context.get_identified_type(name)
            underlying_spec = None
        info = _AggregateInfo(name, kind, definition, llvm_type, (), underlying_spec)
        self._inline_aggregate_infos[key] = info
        if isinstance(definition, (StructDeclaration, UnionDeclaration)):
            for nested in definition.nested_types:
                self._register_named_aggregate((name,), nested)
        self._complete_aggregate(info)
        return info

    def _complete_aggregate(self, info: _AggregateInfo) -> None:
        if info.complete:
            return
        if info.building:
            raise CodegenError(f"aggregate type {info.name!r} contains itself by value")
        info.building = True
        try:
            if isinstance(info.definition, EnumDeclaration):
                value_type = self._value_type(info.definition.value_type)
                if not isinstance(value_type, ir.IntType) or value_type.width == 1:
                    raise CodegenError("enum value types must be integer types")
                info.llvm_type = value_type
                seen_members: set[str] = set()
                for member in info.definition.members:
                    if member.name in seen_members:
                        raise CodegenError(f"duplicate enum member: {member.name}")
                    seen_members.add(member.name)
                    value = self._enum_integer_value(member.value)
                    constant = self._integer_constant(
                        value,
                        value_type,
                        info.definition.value_type.name.startswith("u")
                        or info.definition.value_type.name == "usize",
                        str(value),
                    )
                    self._enum_values[f"{info.name}.{member.name}"] = (
                        constant,
                        info.definition.value_type.name,
                    )
            else:
                fields = info.definition.fields
                field_names: set[str] = set()
                field_values: list[tuple[VariableDeclaration, ir.Type]] = []
                for field in fields:
                    if field.name in field_names:
                        raise CodegenError(
                            f"duplicate field {field.name!r} in type {info.name!r}"
                        )
                    field_names.add(field.name)
                    field_info = self._aggregate_info_for_spec(field.type_spec)
                    if (
                        field_info is not None
                        and field_info.building
                        and field.type_spec.pointer_depth == 0
                    ):
                        raise CodegenError(
                            f"aggregate type {info.name!r} contains recursive field "
                            f"{field.name!r} by value"
                        )
                    field_type = self._value_type(field.type_spec)
                    if (
                        field.type_spec.name == "void"
                        and not field.type_spec.pointer_depth
                    ):
                        raise CodegenError("a field cannot have type void")
                    field_values.append((field, field_type))
                info.fields = tuple(field_values)
                if not isinstance(info.llvm_type, ir.IdentifiedStructType):
                    raise CodegenError(f"invalid aggregate type {info.name!r}")
                if info.kind == "struct":
                    info.llvm_type.set_body(
                        *(field_type for _, field_type in field_values)
                    )
                else:
                    if not field_values:
                        raise CodegenError("a union must contain at least one field")
                    layouts = [
                        self._type_layout(field_type) for _, field_type in field_values
                    ]
                    max_size = max(size for size, _ in layouts)
                    max_alignment = max(alignment for _, alignment in layouts)
                    align_index = max(
                        range(len(layouts)), key=lambda index: layouts[index][1]
                    )
                    align_type = field_values[align_index][1]
                    align_size = layouts[align_index][0]
                    union_size = self._round_up(max_size, max_alignment)
                    padding = union_size - align_size
                    body = [align_type]
                    if padding:
                        body.append(ir.ArrayType(ir.IntType(8), padding))
                    info.llvm_type.set_body(*body)
            info.complete = True
            if info.llvm_type is not None and info.kind != "enum":
                self._aggregate_infos_by_ir_type[id(info.llvm_type)] = info
        finally:
            info.building = False

    @staticmethod
    def _round_up(size: int, alignment: int) -> int:
        return (size + alignment - 1) // alignment * alignment

    def _type_layout(self, value_type: ir.Type) -> tuple[int, int]:
        if isinstance(value_type, ir.IntType):
            size = max(1, (value_type.width + 7) // 8)
            return size, min(16, 1 << (size - 1).bit_length())
        if isinstance(value_type, ir.FloatType):
            return 4, 4
        if isinstance(value_type, ir.DoubleType):
            return 8, 8
        if isinstance(value_type, ir.PointerType):
            size = ctypes.sizeof(ctypes.c_void_p)
            return size, size
        if isinstance(value_type, ir.ArrayType):
            size, alignment = self._type_layout(value_type.element)
            stride = self._round_up(size, alignment)
            return stride * value_type.count, alignment
        if isinstance(value_type, ir.IdentifiedStructType):
            info = self._aggregate_infos_by_ir_type.get(id(value_type))
            if info is None or info.kind == "enum":
                raise CodegenError(f"cannot determine layout for {value_type}")
            if info.kind == "union":
                layouts = [
                    self._type_layout(field_type) for _, field_type in info.fields
                ]
                alignment = max(item[1] for item in layouts)
                return (
                    self._round_up(max(item[0] for item in layouts), alignment),
                    alignment,
                )
            size = 0
            alignment = 1
            for _, field_type in info.fields:
                field_size, field_alignment = self._type_layout(field_type)
                size = self._round_up(size, field_alignment) + field_size
                alignment = max(alignment, field_alignment)
            return self._round_up(size, alignment), alignment
        if isinstance(value_type, ir.LiteralStructType):
            size = 0
            alignment = 1
            for field_type in value_type.elements:
                field_size, field_alignment = self._type_layout(field_type)
                size = self._round_up(size, field_alignment) + field_size
                alignment = max(alignment, field_alignment)
            return self._round_up(size, alignment), alignment
        raise CodegenError(f"cannot determine layout for {value_type}")

    def _enum_integer_value(self, expression: Expression) -> int:
        if isinstance(expression, NumberLiteral):
            value = self._integer_literal_value(expression)
            if value is not None:
                return value
        if isinstance(expression, UnaryOperation) and isinstance(
            expression.operand, NumberLiteral
        ):
            value = self._integer_literal_value(expression.operand)
            if value is not None and expression.operator in {
                TOKEN_TYPE.PLUS,
                TOKEN_TYPE.MINUS,
            }:
                return value if expression.operator == TOKEN_TYPE.PLUS else -value
        raise CodegenError("enum members require an integer literal value")

    @staticmethod
    def _mangle(path: tuple[str, ...]) -> str:
        return "__nitro_" + "_".join(f"{len(part)}{part}" for part in path)

    def _function_type(
        self, return_spec: TypeSpec, parameter_specs: tuple[TypeSpec, ...]
    ) -> ir.FunctionType:
        is_void = return_spec.name == "void" and not return_spec.pointer_depth
        return_type = ir.VoidType() if is_void else self._value_type(return_spec)
        parameter_types = tuple(self._value_type(spec) for spec in parameter_specs)
        return ir.FunctionType(return_type, parameter_types)

    def _emit_function_bodies(self) -> None:
        pending = deque()
        pending_ids: set[int] = set()

        def enqueue(symbol: _FunctionSymbol) -> None:
            identity = id(symbol)
            if (
                identity not in self._emitted_function_ids
                and identity not in pending_ids
            ):
                pending.append(symbol)
                pending_ids.add(identity)

        for symbol in self._function_symbols.values():
            enqueue(symbol)
        for symbol in self._generic_function_variants.values():
            enqueue(symbol)

        previous_queue = self._function_body_queue
        self._function_body_queue = enqueue
        try:
            while pending:
                symbol = pending.popleft()
                pending_ids.discard(id(symbol))
                if id(symbol) in self._emitted_function_ids:
                    continue
                self._emitted_function_ids.add(id(symbol))
                if not isinstance(symbol.declaration, FunctionDeclaration):
                    continue
                declaration = symbol.declaration
                self._diagnostic_module = symbol.path[0]
                self._current_module_path = symbol.path[:-1]
                self.builder = ir.IRBuilder(symbol.function.append_basic_block("entry"))
                self.variables = self._visible_variables(symbol.path[:-1])
                self.functions = self._visible_functions(symbol.path[:-1])
                self.generic_functions = self._visible_generic_functions(
                    symbol.path[:-1]
                )
                self._current_return_type = symbol.return_type
                self._scopes.append(set())
                try:
                    for parameter, argument in zip(
                        declaration.parameters, symbol.function.args
                    ):
                        argument.name = parameter.name
                        value_type = self._value_type(parameter.type_spec)
                        slot = self.builder.alloca(value_type, name=parameter.name)
                        self.builder.store(argument, slot)
                        self.variables[parameter.name] = (
                            slot,
                            value_type,
                            parameter.type_spec.is_volatile,
                            parameter.type_spec,
                        )
                        self._scopes[-1].add(parameter.name)
                    self._emit_statements(declaration.body.statements)
                    if not self.builder.block.is_terminated:
                        if (
                            symbol.return_type.name == "void"
                            and not symbol.return_type.pointer_depth
                        ):
                            self.builder.ret_void()
                        else:
                            raise CodegenError(
                                f"function {declaration.name!r} may finish without returning a value"
                            )
                finally:
                    self._scopes.pop()
        finally:
            self._function_body_queue = previous_queue
            self._current_return_type = None

    def _instantiate_generic_function(
        self,
        path: tuple[str, ...],
        template: FunctionDeclaration,
        arguments: tuple[TypeSpec, ...],
    ) -> _FunctionSymbol:
        if len(arguments) != len(template.generic_parameters):
            raise CodegenError(
                f"generic function {template.name!r} expects "
                f"{len(template.generic_parameters)} type argument(s), got {len(arguments)}"
            )
        key = (path, arguments)
        existing = self._generic_function_variants.get(key)
        if existing is not None:
            return existing
        mapping = dict(zip(template.generic_parameters, arguments))
        specialized = self._substitute_generic(template, mapping)
        specialized = replace(specialized, generic_parameters=())
        parameter_types = tuple(item.type_spec for item in specialized.parameters)
        function_type = self._function_type(specialized.return_type, parameter_types)
        variant_path = (
            *path,
            "variant",
            *(self._type_key(item) for item in arguments),
        )
        function = ir.Function(
            self.module,
            function_type,
            name=self._mangle(variant_path),
        )
        function.linkage = "linkonce_odr" if template.exported else "internal"
        if template.inlined:
            function.attributes.add("alwaysinline")
        symbol = _FunctionSymbol(
            path,
            specialized,
            function,
            specialized.return_type,
            parameter_types,
        )
        self._generic_function_variants[key] = symbol
        if self._function_body_queue is not None:
            self._function_body_queue(symbol)
        return symbol

    def _visible_generic_functions(
        self, context: tuple[str, ...]
    ) -> dict[str, tuple[tuple[str, ...], FunctionDeclaration]]:
        cached = self._visible_generic_functions_cache.get(context)
        if cached is not None:
            return cached
        visible: dict[str, tuple[tuple[str, ...], FunctionDeclaration]] = {}

        def bind(name, path, declaration):
            existing = visible.get(name)
            if existing is not None and existing[0] != path:
                raise CodegenError(f"ambiguous imported or module function: {name}")
            visible[name] = (path, declaration)

        for path, declaration in self._generic_function_templates.items():
            owner = path[:-1]
            if path[0] != context[0]:
                continue
            if owner == context or (
                len(owner) < len(context) and context[: len(owner)] == owner
            ):
                bind(path[-1], path, declaration)
            elif owner[: len(context)] == context:
                bind(".".join(path[len(context) :]), path, declaration)

        for depth in range(1, len(context) + 1):
            for imported in self._module_imports.get(context[:depth], ()):
                target = imported.path
                for path, declaration in self._generic_function_templates.items():
                    if path[: len(target)] != target:
                        continue
                    if not self._is_generic_function_exported(path):
                        continue
                    if path == target:
                        bind(target[-1], path, declaration)
                        continue
                    if len(target) == 1:
                        qualified = target[0] + "." + ".".join(path[1:])
                    else:
                        qualified = target[-1] + "." + ".".join(path[len(target) :])
                    bind(qualified, path, declaration)
        self._visible_generic_functions_cache[context] = visible
        return visible

    def _is_generic_function_exported(self, path: tuple[str, ...]) -> bool:
        declaration = self._generic_function_templates[path]
        if not declaration.exported:
            return False
        for length in range(2, len(path)):
            module = self._module_infos.get(path[:length])
            if module is None or not module.exported:
                return False
        return True

    def _validate_inline_recursion(self) -> None:
        graph: dict[tuple[str, ...], set[tuple[str, ...]]] = {}
        declarations = {
            path: symbol.declaration
            for path, symbol in self._function_symbols.items()
            if isinstance(symbol.declaration, FunctionDeclaration)
        }
        declarations.update(self._generic_function_templates)

        def calls_in(value):
            if isinstance(value, Call):
                yield value
            if isinstance(value, (tuple, list)):
                for item in value:
                    yield from calls_in(item)
            elif is_dataclass(value):
                for item in fields(value):
                    yield from calls_in(getattr(value, item.name))

        for path, declaration in declarations.items():
            graph[path] = set()
            context = path[:-1]
            visible = self._visible_functions(context)
            generic_visible = self._visible_generic_functions(context)
            for call in calls_in(declaration.body):
                name = self._expression_name(call.callee)
                if name is None:
                    continue
                if call.type_arguments:
                    target = generic_visible.get(name)
                    if target is not None:
                        graph[path].add(target[0])
                else:
                    target = visible.get(name)
                    if target is not None and isinstance(
                        target.declaration, FunctionDeclaration
                    ):
                        graph[path].add(target.path)

        for path, declaration in declarations.items():
            if not declaration.inlined:
                continue
            pending = list(graph.get(path, ()))
            visited: set[tuple[str, ...]] = set()
            while pending:
                target = pending.pop()
                if target == path:
                    raise CodegenError(
                        f"inline function {declaration.name!r} cannot be recursive"
                    )
                if target in visited:
                    continue
                visited.add(target)
                pending.extend(graph.get(target, ()))

    def _load_variable(self, slot: ir.Value, spec: TypeSpec) -> ir.Value:
        if spec.is_volatile:
            value = _VolatileLoad(self.builder.block, slot, align=spec.alignment)
            self.builder._insert(value)
            return value
        value = self.builder.load(slot, align=spec.alignment)
        if spec.is_once:
            value.set_metadata("invariant.load", self.module.add_metadata([]))
        return value

    def _visible_functions(
        self, context: tuple[str, ...]
    ) -> dict[str, _FunctionSymbol]:
        cached = self._visible_functions_cache.get(context)
        if cached is not None:
            return cached
        visible: dict[str, _FunctionSymbol] = {}

        def bind(name: str, symbol: _FunctionSymbol) -> None:
            existing = visible.get(name)
            if existing is not None and existing.function is not symbol.function:
                raise CodegenError(f"ambiguous imported or module function: {name}")
            visible[name] = symbol

        for path, symbol in self._function_symbols.items():
            owner = path[:-1]
            if path[0] != context[0]:
                continue
            if owner == context or (
                len(owner) < len(context) and context[: len(owner)] == owner
            ):
                bind(path[-1], symbol)
            elif owner[: len(context)] == context:
                bind(".".join(path[len(context) :]), symbol)

        for scope_depth in range(1, len(context) + 1):
            for declaration in self._module_imports.get(context[:scope_depth], ()):
                target = declaration.path
                if len(target) == 1:
                    for path, symbol in self._function_symbols.items():
                        if path[0] == target[0] and self._is_function_exported(path):
                            bind(target[0] + "." + ".".join(path[1:]), symbol)
                else:
                    for path, symbol in self._function_symbols.items():
                        if path[: len(target)] == target and self._is_function_exported(
                            path
                        ):
                            bind(
                                target[-1] + "." + ".".join(path[len(target) :]), symbol
                            )
                            if path == target:
                                bind(target[-1], symbol)
        self._visible_functions_cache[context] = visible
        return visible

    def _is_function_exported(self, path: tuple[str, ...]) -> bool:
        symbol = self._function_symbols[path]
        if (
            not isinstance(symbol.declaration, FunctionDeclaration)
            or not symbol.declaration.exported
        ):
            return False
        for length in range(2, len(path)):
            module = self._module_infos.get(path[:length])
            if module is None or not module.exported:
                return False
        return True

    def _effective_global_spec(self, declaration: VariableDeclaration) -> TypeSpec:
        spec = declaration.type_spec
        if not spec.is_array or spec.array_size is not None:
            return spec
        initializer = declaration.initializer
        if isinstance(initializer, ArrayLiteral):
            size = len(initializer.elements)
        elif (
            isinstance(initializer, TextLiteral)
            and initializer.token_type == TOKEN_TYPE.STRING
        ):
            size = len(self._decode_text(initializer))
        else:
            raise CodegenError("an unsized array needs a string or array initializer")
        if size <= 0:
            raise CodegenError("an array length must be positive")
        return TypeSpec(
            spec.name,
            spec.pointer_depth,
            size,
            spec.is_array,
            spec.is_const,
            spec.is_volatile,
            spec.alignment,
            spec.function_return,
            spec.function_parameters,
            spec.aggregate_definition,
            spec.is_once,
            spec.generic_arguments,
        )

    def _is_exported_to_other_file(self, path: tuple[str, ...]) -> bool:
        if len(path) < 2 or not self._global_symbols[path].declaration.exported:
            return False
        for length in range(2, len(path)):
            module = self._module_infos.get(path[:length])
            if module is None or not module.exported:
                return False
        return True

    def _visible_variables(
        self, context: tuple[str, ...]
    ) -> dict[str, tuple[ir.Value, ir.Type, bool, TypeSpec]]:
        cached = self._visible_variables_cache.get(context)
        if cached is not None:
            return dict(cached)
        visible: dict[str, tuple[ir.Value, ir.Type, bool, TypeSpec]] = {}
        root = context[0]

        def bind(name: str, symbol: _GlobalSymbol) -> None:
            value = (
                symbol.pointer,
                symbol.value_type,
                symbol.spec.is_volatile,
                symbol.spec,
            )
            existing = visible.get(name)
            if existing is not None and existing[0] is not symbol.pointer:
                raise CodegenError(f"ambiguous imported or module member: {name}")
            visible[name] = value

        for path, symbol in self._global_symbols.items():
            if path[0] != root:
                continue
            owner = path[:-1]
            if owner == context or (
                len(owner) < len(context) and context[: len(owner)] == owner
            ):
                bind(path[-1], symbol)
            elif owner[: len(context)] == context:
                bind(".".join(path[len(context) :]), symbol)

        ancestors = [context[:depth] for depth in range(1, len(context) + 1)]
        for scope in ancestors:
            for import_declaration in self._module_imports.get(scope, ()):
                imported_root = import_declaration.path[0]
                target_prefix = (imported_root,)
                if imported_root not in self._source_programs:
                    raise CodegenError(
                        f"imported module {imported_root!r} was not loaded"
                    )
                if len(import_declaration.path) == 1:
                    for path, symbol in self._global_symbols.items():
                        if path[0] == imported_root and self._is_exported_to_other_file(
                            path
                        ):
                            alias = imported_root + "." + ".".join(path[1:])
                            bind(alias, symbol)
                    continue

                target_prefix = (*target_prefix, *import_declaration.path[1:])
                target_symbol = self._global_symbols.get(target_prefix)
                if target_symbol is not None:
                    if not self._is_exported_to_other_file(target_prefix):
                        raise CodegenError(
                            f"cannot import private symbol {'.'.join(target_prefix)}"
                        )
                    bind(import_declaration.path[-1], target_symbol)
                    continue

                target_module = self._module_infos.get(target_prefix)
                if target_module is None or not all(
                    self._module_infos.get(
                        target_prefix[:depth], _ModuleInfo((), False)
                    ).exported
                    for depth in range(2, len(target_prefix) + 1)
                ):
                    raise CodegenError(
                        f"imported member {'.'.join(target_prefix)!r} does not exist or is private"
                    )
                for path, symbol in self._global_symbols.items():
                    if path[
                        : len(target_prefix)
                    ] == target_prefix and self._is_exported_to_other_file(path):
                        alias = (
                            target_prefix[-1]
                            + "."
                            + ".".join(path[len(target_prefix) :])
                        )
                        bind(alias, symbol)

        self._visible_variables_cache[context] = visible
        return dict(visible)
