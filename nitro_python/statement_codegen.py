"""Focused code-generation methods for Nitro statements."""

from __future__ import annotations

from .codegen_common import *
from .codegen_common import VolatileStore


class StatementMixin:
    def _emit_module_initializers(
        self, module_path: tuple[str, ...], statements: tuple[Statement, ...]
    ) -> None:
        previous_module = self._current_module_path
        self._current_module_path = module_path
        self.variables = self._visible_variables(module_path)
        self.functions = self._visible_functions(module_path)
        self.generic_functions = self._visible_generic_functions(module_path)
        for statement in statements:
            if isinstance(statement, DefineMacro):
                self._emit_module_initializers(
                    module_path, self._define_statements(statement, module_path)
                )
                self.variables = self._visible_variables(module_path)
                self.functions = self._visible_functions(module_path)
                self.generic_functions = self._visible_generic_functions(module_path)
            elif isinstance(statement, MessageMacro):
                self._handle_message_macro(statement, module_path)
            elif isinstance(statement, VariableDeclaration):
                symbol_path = (*module_path, statement.name)
                symbol = self._global_symbols[symbol_path]
                aggregate_info = self._aggregate_info_for_spec(symbol.spec)
                is_record = aggregate_info is not None and aggregate_info.kind in {
                    "struct",
                    "union",
                }
                if symbol_path in self._static_globals or (
                    statement.initializer is None and not is_record
                ):
                    continue
                spec = symbol.spec
                if is_record:
                    self._initialize_aggregate(
                        symbol.pointer, aggregate_info, statement.initializer
                    )
                    continue
                if spec.is_array:
                    self._initialize_array(
                        symbol.pointer, symbol.value_type, spec, statement.initializer
                    )
                    continue
                value = self._emit_for_type(
                    statement.initializer,
                    symbol.value_type,
                    unsigned=spec.name.startswith("u")
                    or spec.name in {"usize", "bool"},
                    expected_name=spec.name,
                )
                if spec.is_volatile:
                    self.builder._insert(
                        VolatileStore(
                            self.builder.block, value, symbol.pointer, spec.alignment
                        )
                    )
                else:
                    self.builder.store(value, symbol.pointer, align=spec.alignment)
            elif isinstance(statement, (ForeignDeclaration, ExposeDeclaration)):
                continue
            elif isinstance(statement, ModuleDeclaration):
                self._emit_module_initializers(
                    (*module_path, statement.name), statement.statements
                )
                self.variables = self._visible_variables(module_path)
                self.functions = self._visible_functions(module_path)
                self.generic_functions = self._visible_generic_functions(module_path)
        self._current_module_path = previous_module

    def _emit_runtime_statements(
        self, module_path: tuple[str, ...], statements: tuple[Statement, ...]
    ) -> None:
        previous_module = self._current_module_path
        self._current_module_path = module_path
        self._diagnostic_module = module_path[0]
        self.variables = self._visible_variables(module_path)
        self.functions = self._visible_functions(module_path)
        self.generic_functions = self._visible_generic_functions(module_path)
        for statement in statements:
            if isinstance(statement, DefineMacro):
                self._emit_runtime_statements(
                    module_path, self._define_statements(statement, module_path)
                )
                self.variables = self._visible_variables(module_path)
                self.functions = self._visible_functions(module_path)
                self.generic_functions = self._visible_generic_functions(module_path)
            elif isinstance(statement, MessageMacro):
                self._handle_message_macro(statement, module_path)
            elif isinstance(statement, IfStatement):
                self._emit_if(statement)
            elif isinstance(statement, MatchStatement):
                self._emit_match(statement)
            elif isinstance(statement, WhileStatement):
                self._emit_while(statement)
            elif isinstance(statement, ForStatement):
                self._emit_for(statement)
            elif isinstance(statement, LoopStatement):
                self._emit_loop(statement)
            elif isinstance(statement, BreakStatement):
                self._emit_loop_control(statement, is_break=True)
            elif isinstance(statement, ContinueStatement):
                self._emit_loop_control(statement, is_break=False)
            elif isinstance(statement, BlockStatement):
                self._emit_block(statement.block)
            elif isinstance(statement, Assignment):
                self._emit_assignment(statement)
            elif isinstance(statement, FunctionDeclaration):
                continue
            elif isinstance(statement, (ForeignDeclaration, ExposeDeclaration)):
                continue
            elif isinstance(statement, ModuleDeclaration):
                self._emit_runtime_statements(
                    (*module_path, statement.name), statement.statements
                )
                self.variables = self._visible_variables(module_path)
                self.functions = self._visible_functions(module_path)
                self.generic_functions = self._visible_generic_functions(module_path)
            elif isinstance(
                statement,
                (
                    ImportDeclaration,
                    VariableDeclaration,
                    ForeignDeclaration,
                    ExposeDeclaration,
                    FunctionDeclaration,
                ),
            ):
                continue
        self._current_module_path = previous_module

    def _constant_initializer(
        self, expression: Expression | None, value_type: ir.Type, spec: TypeSpec
    ) -> ir.Constant | None:
        if isinstance(expression, MetaValue):
            if expression.name == "env":
                if expression.value_argument is None:
                    raise CodegenError("$env requires a string key")
                key = self._decode_text(expression.value_argument).decode("utf-8")
                env_spec, env_expression = self._environment_binding(key)
                if self._type_name(env_spec) != self._type_name(spec):
                    raise CodegenError(
                        f"$env({key!r}) has type {self._type_name(env_spec)}, "
                        f"expected {self._type_name(spec)}"
                    )
                return self._constant_initializer(env_expression, value_type, spec)
            value = self._meta_value(expression)
            if isinstance(value, bool) and spec.name == "bool":
                return ir.Constant(value_type, int(value))
            if isinstance(value, int) and isinstance(value_type, ir.IntType):
                return self._integer_constant(
                    value,
                    value_type,
                    spec.name.startswith("u") or spec.name == "usize",
                    str(value),
                )
            if isinstance(value, str) and isinstance(value_type, ir.PointerType):
                return self._constant_string_pointer(value)
            if isinstance(value, str) and isinstance(value_type, ir.ArrayType):
                raw = value.encode("utf-8")
                if len(raw) != value_type.count or not isinstance(
                    value_type.element, ir.IntType
                ):
                    raise CodegenError("string length does not match the array length")
                return ir.Constant(
                    value_type,
                    [ir.Constant(value_type.element, byte) for byte in raw],
                )
            return None
        if (
            isinstance(expression, Cast)
            and isinstance(value_type, ir.IntType)
            and value_type.width > 1
            and self._type_name(expression.target) == self._type_name(spec)
        ):
            integer = self._integer_constant_expression_value(expression.operand)
            if integer is not None:
                return ir.Constant(value_type, integer % (1 << value_type.width))
        aggregate_info = self._aggregate_info_for_type(value_type)
        if aggregate_info is not None:
            if aggregate_info.kind == "union":
                return ir.Constant(value_type, None) if expression is None else None
            if isinstance(expression, StructLiteral):
                if expression.type_name and expression.type_name != aggregate_info.name:
                    raise CodegenError(
                        f"cannot initialize {aggregate_info.name!r} with {expression.type_name!r}"
                    )
                expressions = expression.values
            elif isinstance(expression, ArrayLiteral):
                expressions = expression.elements
            elif expression is None:
                expressions = ()
            else:
                return None
            if len(expressions) > len(aggregate_info.fields):
                raise CodegenError(
                    f"too many values for struct {aggregate_info.name!r}"
                )
            values: list[ir.Constant] = []
            for index, (field, field_type) in enumerate(aggregate_info.fields):
                field_expression = (
                    expressions[index]
                    if index < len(expressions)
                    else field.initializer
                )
                if field_expression is None:
                    values.append(ir.Constant(field_type, None))
                    continue
                constant = self._constant_initializer(
                    field_expression, field_type, field.type_spec
                )
                if constant is None:
                    return None
                values.append(constant)
            return ir.Constant(value_type, values)
        if expression is None:
            return ir.Constant(value_type, None)
        enum_name = self._expression_name(expression)
        if enum_name in self._enum_values:
            constant, _ = self._enum_values[enum_name]
            return constant if constant.type == value_type else None
        if isinstance(expression, NumberLiteral):
            if isinstance(value_type, (ir.FloatType, ir.DoubleType)):
                if expression.token_type == TOKEN_TYPE.FLOAT:
                    return ir.Constant(value_type, float(expression.value))
                return None
            integer = self._integer_literal_value(expression)
            if integer is not None and isinstance(value_type, ir.IntType):
                if spec.name == "bool":
                    return None
                return self._integer_constant(
                    integer,
                    value_type,
                    spec.name.startswith("u") or spec.name == "usize",
                    expression.value,
                )
        if isinstance(expression, UnaryOperation) and isinstance(
            expression.operand, NumberLiteral
        ):
            integer = self._integer_literal_value(expression.operand)
            if integer is not None and isinstance(value_type, ir.IntType):
                if expression.operator == TOKEN_TYPE.MINUS:
                    integer = -integer
                elif expression.operator != TOKEN_TYPE.PLUS:
                    return None
                return self._integer_constant(
                    integer,
                    value_type,
                    spec.name.startswith("u") or spec.name == "usize",
                    str(integer),
                )
            if (
                expression.operator in {TOKEN_TYPE.PLUS, TOKEN_TYPE.MINUS}
                and expression.operand.token_type == TOKEN_TYPE.FLOAT
            ):
                if isinstance(value_type, (ir.FloatType, ir.DoubleType)):
                    value = float(expression.operand.value)
                    return ir.Constant(
                        value_type,
                        -value if expression.operator == TOKEN_TYPE.MINUS else value,
                    )
        if isinstance(expression, BooleanLiteral) and spec.name == "bool":
            return ir.Constant(value_type, int(expression.value))
        if isinstance(expression, NullLiteral) and isinstance(
            value_type, ir.PointerType
        ):
            return ir.Constant(value_type, None)
        if (
            isinstance(expression, TextLiteral)
            and expression.token_type == TOKEN_TYPE.CHARACTER
        ):
            raw = self._decode_text(expression)
            if len(raw) == 1 and isinstance(value_type, ir.IntType):
                return ir.Constant(value_type, raw[0])
        if (
            isinstance(expression, TextLiteral)
            and expression.token_type == TOKEN_TYPE.STRING
        ):
            if isinstance(value_type, ir.PointerType) and isinstance(
                value_type.pointee, ir.IntType
            ):
                return self._constant_string_pointer(self._decode_text(expression))
            if isinstance(value_type, ir.ArrayType) and isinstance(
                value_type.element, ir.IntType
            ):
                raw = self._decode_text(expression)
                if len(raw) != value_type.count:
                    raise CodegenError("string length does not match the array length")
                return ir.Constant(
                    value_type, [ir.Constant(value_type.element, byte) for byte in raw]
                )
        if isinstance(expression, ArrayLiteral) and isinstance(
            value_type, ir.ArrayType
        ):
            if len(expression.elements) != value_type.count:
                raise CodegenError("array initializer has the wrong number of elements")
            values = [
                self._constant_initializer(item, value_type.element, spec)
                for item in expression.elements
            ]
            if all(value is not None for value in values):
                return ir.Constant(value_type, values)
        return None

    def _emit_statements(self, statements: tuple[Statement, ...]) -> None:
        self._scopes.append(set())
        try:
            for statement in statements:
                if self.builder.block.is_terminated:
                    break
                try:
                    self._emit_statement(statement)
                except CodegenError as error:
                    if error.source_path is not None:
                        raise
                    program = self._source_programs.get(self._diagnostic_module)
                    positions = program.source_positions if program else None
                    position = positions.get(id(statement)) if positions else None
                    if (
                        program is None
                        or program.source_path is None
                        or program.source_text is None
                        or position is None
                    ):
                        raise
                    line = program.source_text.count("\n", 0, position) + 1
                    line_start = program.source_text.rfind("\n", 0, position) + 1
                    column = position - line_start + 1
                    source_lines = program.source_text.splitlines()
                    source_line = (
                        source_lines[line - 1] if line <= len(source_lines) else ""
                    )
                    raise CodegenError(
                        error.message,
                        program.source_path,
                        line,
                        column,
                        source_line,
                    ) from error
        finally:
            self._scopes.pop()

    def _emit_statement(self, statement: Statement) -> None:
        if isinstance(statement, VariableDeclaration):
            if statement.exported:
                raise CodegenError("export is only valid for module-level declarations")
            self._emit_declaration(statement)
        elif isinstance(statement, IfStatement):
            self._emit_if(statement)
        elif isinstance(statement, MatchStatement):
            self._emit_match(statement)
        elif isinstance(statement, WhileStatement):
            self._emit_while(statement)
        elif isinstance(statement, ForStatement):
            self._emit_for(statement)
        elif isinstance(statement, LoopStatement):
            self._emit_loop(statement)
        elif isinstance(statement, BreakStatement):
            self._emit_loop_control(statement, is_break=True)
        elif isinstance(statement, ContinueStatement):
            self._emit_loop_control(statement, is_break=False)
        elif isinstance(statement, RawStatement):
            self._emit_raw(statement)
        elif isinstance(statement, DefineMacro):
            self._emit_block(
                Block(self._define_statements(statement, self._current_module_path))
            )
        elif isinstance(statement, MessageMacro):
            self._handle_message_macro(statement, self._current_module_path)
        elif isinstance(statement, OperatorDirective):
            raise CodegenError("arithmetic directives are only valid at module scope")
        elif isinstance(statement, BlockStatement):
            self._emit_block(statement.block)
        elif isinstance(statement, Assignment):
            self._emit_assignment(statement)
        elif isinstance(statement, ReturnStatement):
            self._emit_return(statement)
        elif isinstance(statement, ExpressionStatement):
            if isinstance(statement.expression, Call):
                self._emit_call(statement.expression, allow_void=True)
            else:
                self._emit_expression(statement.expression)
        else:
            raise CodegenError(f"unsupported statement: {type(statement).__name__}")

    def _emit_raw(self, statement: RawStatement) -> None:
        templates: list[str] = []
        outputs: list[tuple[ir.Value, ir.Type, bool, TypeSpec, str]] = []
        inputs: list[tuple[ir.Value, ir.Type | None, str | None]] = []
        clobbers: list[str] = []
        phase = 0

        for entry in statement.entries:
            try:
                template = self._decode_text(entry.template).decode("utf-8")
                constraint = self._decode_text(entry.constraint).decode("utf-8")
            except UnicodeDecodeError as error:
                raise CodegenError(
                    "inline assembly templates and constraints must be valid UTF-8"
                ) from error
            if not constraint:
                raise CodegenError("an inline assembly constraint cannot be empty")
            if "," in constraint:
                raise CodegenError(
                    "each raw entry must contain exactly one LLVM constraint"
                )
            if constraint.startswith("+"):
                raise CodegenError(
                    "LLVM inline assembly does not support '+' constraints; "
                    "use an output and a tied numeric input constraint"
                )

            templates.append(template)
            if constraint.startswith("~"):
                phase = 2
                if entry.value is not None:
                    raise CodegenError("a clobber constraint cannot have a value")
                clobbers.append(constraint)
                continue

            if constraint.startswith("="):
                if phase != 0:
                    raise CodegenError(
                        "raw output constraints must appear before inputs and clobbers"
                    )
                if entry.value is None:
                    raise CodegenError("an output constraint needs a destination")
                if constraint.startswith("=*"):
                    raise CodegenError(
                        "indirect inline assembly outputs are not supported; "
                        "use an ordinary output constraint"
                    )
                lvalue = self._resolve_lvalue(entry.value)
                if lvalue is None:
                    raise CodegenError(
                        "an inline assembly output must target a variable, field, "
                        "or dereferenced pointer"
                    )
                slot, value_type, is_volatile, spec = lvalue
                if spec.is_const:
                    raise CodegenError(
                        "cannot write inline assembly output to a const value"
                    )
                if isinstance(value_type, (ir.ArrayType, ir.FunctionType, ir.VoidType)):
                    raise CodegenError(
                        f"unsupported inline assembly output type: {value_type}"
                    )
                outputs.append((slot, value_type, is_volatile, spec, constraint))
                continue

            if phase == 2:
                raise CodegenError("raw input constraints must appear before clobbers")
            phase = 1
            if entry.value is None:
                raise CodegenError("an input constraint needs a value")
            expected_type = None
            expected_name = None
            if constraint.isdecimal():
                output_index = int(constraint)
                if output_index >= len(outputs):
                    raise CodegenError(
                        f"tied input constraint {constraint!r} has no preceding output"
                    )
                expected_type = outputs[output_index][1]
                expected_name = self._type_name(outputs[output_index][3])
            value, _ = self._emit_expression(
                entry.value,
                expected_type=expected_type,
                expected_name=expected_name,
            )
            inputs.append((value, expected_type, constraint))

        constraints = [output[4] for output in outputs]
        constraints.extend(item[2] for item in inputs)
        constraints.extend(clobbers)
        output_types = [output[1] for output in outputs]
        if not output_types:
            return_type: ir.Type = ir.VoidType()
        elif len(output_types) == 1:
            return_type = output_types[0]
        else:
            return_type = ir.LiteralStructType(output_types)
        function_type = ir.FunctionType(
            return_type, [value.type for value, _, _ in inputs]
        )
        result = self.builder.asm(
            function_type,
            "\n".join(templates),
            ",".join(constraints),
            [value for value, _, _ in inputs],
            side_effect=True,
        )

        if len(outputs) == 1:
            output_values = [result]
        elif outputs:
            output_values = [
                self.builder.extract_value(result, index)
                for index in range(len(outputs))
            ]
        else:
            output_values = []
        for output, value in zip(outputs, output_values):
            slot, _, is_volatile, spec, _ = output
            if is_volatile:
                self.builder._insert(
                    VolatileStore(self.builder.block, value, slot, spec.alignment)
                )
            else:
                self.builder.store(value, slot, align=spec.alignment)

    def _emit_return(self, statement: ReturnStatement) -> None:
        return_spec = self._current_return_type
        if return_spec is None:
            raise CodegenError("return can only be used inside a function")
        is_void = return_spec.name == "void" and return_spec.pointer_depth == 0
        if statement.value is None:
            if not is_void:
                raise CodegenError("a non-void function must return a value")
            self.builder.ret_void()
            return
        if is_void:
            raise CodegenError("a void function cannot return a value")
        self.builder.ret(
            self._emit_for_type(
                statement.value,
                self._value_type(return_spec),
                unsigned=return_spec.name.startswith("u")
                or return_spec.name in {"usize", "bool"},
                expected_name=self._type_name(return_spec),
            )
        )

    def _emit_block(self, block: Block) -> None:
        previous_variables = self.variables.copy()
        try:
            self._emit_statements(block.statements)
        finally:
            self.variables = previous_variables

    def _emit_if(self, statement: IfStatement) -> None:
        function = self.builder.function
        merge_block = function.append_basic_block("if.end")
        condition_block = self.builder.block
        all_branches_terminate = True

        for index, (condition, body) in enumerate(statement.branches):
            self.builder.position_at_end(condition_block)
            info = self._infer_expression_type(condition)
            if info is None or info[0] != ir.IntType(1) or info[1] != "bool":
                raise CodegenError("if conditions must evaluate to bool")
            condition_value, _ = self._emit_expression(condition)
            body_block = function.append_basic_block("if.then")
            has_following = (
                index + 1 < len(statement.branches) or statement.else_block is not None
            )
            next_block = (
                function.append_basic_block("if.next") if has_following else merge_block
            )
            self.builder.cbranch(condition_value, body_block, next_block)

            self.builder.position_at_end(body_block)
            self._emit_block(body)
            branch_terminated = self.builder.block.is_terminated
            if not branch_terminated:
                self.builder.branch(merge_block)
                all_branches_terminate = False
            condition_block = next_block

        if statement.else_block is not None:
            self.builder.position_at_end(condition_block)
            self._emit_block(statement.else_block)
            else_terminated = self.builder.block.is_terminated
            if not else_terminated:
                self.builder.branch(merge_block)
                all_branches_terminate = False

        self.builder.position_at_end(merge_block)
        if statement.else_block is not None and all_branches_terminate:
            self.builder.unreachable()

    def _emit_match(self, statement: MatchStatement) -> None:
        value_info = self._infer_expression_type(statement.value)
        if value_info is None:
            raise CodegenError("match value must have a known type")
        value_type, value_name = value_info
        if not isinstance(
            value_type,
            (ir.IntType, ir.FloatType, ir.DoubleType, ir.PointerType),
        ):
            raise CodegenError(
                "match value must be an integer, float, bool, or pointer"
            )

        unsigned = bool(
            value_name and (value_name.startswith("u") or value_name == "usize")
        )
        value, _ = self._emit_expression(
            statement.value, value_type, value_name, unsigned
        )

        function = self.builder.function
        merge_block = function.append_basic_block("match.end")
        condition_block = self.builder.block
        all_branches_terminate = True

        for index, (case_expression, body) in enumerate(statement.cases):
            self.builder.position_at_end(condition_block)
            case_info = self._infer_expression_type(case_expression)
            if case_info is not None:
                case_type, case_name = case_info
                null_pointer_case = isinstance(
                    case_expression, NullLiteral
                ) and isinstance(value_type, ir.PointerType)
                if not null_pointer_case and (
                    case_type != value_type or case_name != value_name
                ):
                    raise CodegenError(
                        f"match case type {case_name or case_type} does not match "
                        f"match value type {value_name or value_type}"
                    )

            case_value, _ = self._emit_expression(
                case_expression, value_type, value_name, unsigned
            )
            if isinstance(value_type, (ir.FloatType, ir.DoubleType)):
                matches = self.builder.fcmp_ordered("==", value, case_value)
            else:
                matches = self.builder.icmp_unsigned("==", value, case_value)

            has_following = (
                index + 1 < len(statement.cases)
                or bool(statement.else_if_branches)
                or statement.else_block is not None
            )
            case_block = function.append_basic_block("match.case")
            next_block = (
                function.append_basic_block("match.next")
                if has_following
                else merge_block
            )
            self.builder.cbranch(matches, case_block, next_block)

            self.builder.position_at_end(case_block)
            self._emit_block(body)
            if not self.builder.block.is_terminated:
                self.builder.branch(merge_block)
                all_branches_terminate = False
            condition_block = next_block

        for index, (condition, body) in enumerate(statement.else_if_branches):
            self.builder.position_at_end(condition_block)
            condition_info = self._infer_expression_type(condition)
            if (
                condition_info is None
                or condition_info[0] != ir.IntType(1)
                or condition_info[1] != "bool"
            ):
                raise CodegenError("match else-if conditions must evaluate to bool")
            condition_value, _ = self._emit_expression(condition)
            has_following = (
                index + 1 < len(statement.else_if_branches)
                or statement.else_block is not None
            )
            body_block = function.append_basic_block("match.else_if")
            next_block = (
                function.append_basic_block("match.next")
                if has_following
                else merge_block
            )
            self.builder.cbranch(condition_value, body_block, next_block)

            self.builder.position_at_end(body_block)
            self._emit_block(body)
            if not self.builder.block.is_terminated:
                self.builder.branch(merge_block)
                all_branches_terminate = False
            condition_block = next_block

        if statement.else_block is not None:
            self.builder.position_at_end(condition_block)
            self._emit_block(statement.else_block)
            if not self.builder.block.is_terminated:
                self.builder.branch(merge_block)
                all_branches_terminate = False
        else:
            all_branches_terminate = False

        self.builder.position_at_end(merge_block)
        if statement.else_block is not None and all_branches_terminate:
            self.builder.unreachable()

    def _emit_while(self, statement: WhileStatement) -> None:
        function = self.builder.function
        condition_block = function.append_basic_block("while.cond")
        body_block = function.append_basic_block("while.body")
        end_block = function.append_basic_block("while.end")
        if not self.builder.block.is_terminated:
            self.builder.branch(condition_block)

        self.builder.position_at_end(condition_block)
        info = self._infer_expression_type(statement.condition)
        if info is None or info[0] != ir.IntType(1) or info[1] != "bool":
            raise CodegenError("while conditions must evaluate to bool")
        condition, _ = self._emit_expression(statement.condition)
        self.builder.cbranch(condition, body_block, end_block)

        self._loop_targets.append((condition_block, end_block))
        try:
            self.builder.position_at_end(body_block)
            self._emit_block(statement.body)
            if not self.builder.block.is_terminated:
                self.builder.branch(condition_block)
        finally:
            self._loop_targets.pop()
        self.builder.position_at_end(end_block)

    def _emit_loop(self, statement: LoopStatement) -> None:
        function = self.builder.function
        body_block = function.append_basic_block("loop.body")
        end_block = function.append_basic_block("loop.end")
        if not self.builder.block.is_terminated:
            self.builder.branch(body_block)

        self._loop_targets.append((body_block, end_block))
        try:
            self.builder.position_at_end(body_block)
            self._emit_block(statement.body)
            if not self.builder.block.is_terminated:
                self.builder.branch(body_block)
        finally:
            self._loop_targets.pop()
        self.builder.position_at_end(end_block)

    def _emit_for(self, statement: ForStatement) -> None:
        previous_variables = self.variables.copy()
        self._scopes.append(set())
        try:
            if statement.initializer.exported:
                raise CodegenError("export is only valid for module-level declarations")
            self._emit_declaration(statement.initializer)

            function = self.builder.function
            condition_block = function.append_basic_block("for.cond")
            body_block = function.append_basic_block("for.body")
            step_block = function.append_basic_block("for.step")
            end_block = function.append_basic_block("for.end")
            if not self.builder.block.is_terminated:
                self.builder.branch(condition_block)

            self.builder.position_at_end(condition_block)
            info = self._infer_expression_type(statement.condition)
            if info is None or info[0] != ir.IntType(1) or info[1] != "bool":
                raise CodegenError("for conditions must evaluate to bool")
            condition, _ = self._emit_expression(statement.condition)
            self.builder.cbranch(condition, body_block, end_block)

            self._loop_targets.append((step_block, end_block))
            try:
                self.builder.position_at_end(body_block)
                previous_body_variables = self.variables.copy()
                try:
                    self._emit_statements((statement.body,))
                finally:
                    self.variables = previous_body_variables
                if not self.builder.block.is_terminated:
                    self.builder.branch(step_block)

                self.builder.position_at_end(step_block)
                self._emit_assignment(statement.increment)
                if not self.builder.block.is_terminated:
                    self.builder.branch(condition_block)
            finally:
                self._loop_targets.pop()
            self.builder.position_at_end(end_block)
        finally:
            self._scopes.pop()
            self.variables = previous_variables

    def _emit_assignment(self, assignment: Assignment) -> None:
        target = assignment.target
        if isinstance(target, str):
            target = Identifier(target)
        lvalue = self._resolve_lvalue(target)
        if lvalue is None:
            raise CodegenError(
                f"unknown assignment target: {self._expression_name(target)}"
            )
        slot, value_type, is_volatile, spec = lvalue
        if spec.is_const:
            raise CodegenError(
                f"cannot assign to const variable {self._expression_name(target)!r}"
            )
        if isinstance(value_type, ir.ArrayType):
            raise CodegenError("cannot assign to an array")

        unsigned = spec.name.startswith("u") or spec.name in {"usize", "bool"}
        if assignment.operator == TOKEN_TYPE.EQUAL:
            value = self._emit_for_type(
                assignment.value,
                value_type,
                unsigned=unsigned,
                expected_name=self._type_name(spec),
            )
        else:
            operator_map = {
                TOKEN_TYPE.PLUS_EQUAL: TOKEN_TYPE.PLUS,
                TOKEN_TYPE.MINUS_EQUAL: TOKEN_TYPE.MINUS,
                TOKEN_TYPE.ASTERISK_EQUAL: TOKEN_TYPE.ASTERISK,
                TOKEN_TYPE.SLASH_EQUAL: TOKEN_TYPE.SLASH,
            }
            operator = operator_map.get(assignment.operator)
            if operator is None:
                raise CodegenError(
                    f"unsupported assignment operator: {assignment.operator.value}"
                )
            binary = BinaryOperation(target, operator, assignment.value)
            directive = self._operator_directive_for(binary)
            if directive is not None:
                value, _ = self._emit_operator_directive(
                    binary, directive, value_type, self._type_name(spec)
                )
            else:
                left = self._load_variable(slot, spec)
                right = self._emit_for_type(
                    assignment.value,
                    value_type,
                    unsigned=unsigned,
                    expected_name=self._type_name(spec),
                )
                if isinstance(value_type, (ir.FloatType, ir.DoubleType)):
                    operations = {
                        TOKEN_TYPE.PLUS: self.builder.fadd,
                        TOKEN_TYPE.MINUS: self.builder.fsub,
                        TOKEN_TYPE.ASTERISK: self.builder.fmul,
                        TOKEN_TYPE.SLASH: self.builder.fdiv,
                    }
                elif isinstance(value_type, ir.IntType):
                    operations = {
                        TOKEN_TYPE.PLUS: self.builder.add,
                        TOKEN_TYPE.MINUS: self.builder.sub,
                        TOKEN_TYPE.ASTERISK: self.builder.mul,
                        TOKEN_TYPE.SLASH: (
                            self.builder.udiv if unsigned else self.builder.sdiv
                        ),
                    }
                else:
                    raise CodegenError(
                        "compound assignment requires a numeric variable or matching directive"
                    )
                value = operations[operator](left, right)

        if is_volatile:
            self.builder._insert(
                VolatileStore(self.builder.block, value, slot, spec.alignment)
            )
        else:
            self.builder.store(value, slot, align=spec.alignment)

    def _resolve_lvalue(
        self, expression: Expression
    ) -> tuple[ir.Value, ir.Type, bool, TypeSpec] | None:
        if isinstance(expression, Identifier):
            return self.variables.get(expression.name)
        if (
            isinstance(expression, UnaryOperation)
            and expression.operator == TOKEN_TYPE.ASTERISK
        ):
            pointer_info = self._infer_expression_type(expression.operand)
            pointer, _ = self._emit_expression(expression.operand)
            if not isinstance(pointer.type, ir.PointerType):
                raise CodegenError("cannot dereference a non-pointer value")
            if isinstance(pointer.type.pointee, ir.FunctionType):
                raise CodegenError(
                    "a function pointer cannot be used as a data reference"
                )

            pointer_spec = self._expression_spec(expression.operand)
            if pointer_spec is not None and pointer_spec.pointer_depth > 0:
                pointee_spec = TypeSpec(
                    pointer_spec.name,
                    pointer_spec.pointer_depth - 1,
                    None,
                    False,
                    False,
                    False,
                    None,
                    pointer_spec.function_return,
                    pointer_spec.function_parameters,
                    pointer_spec.aggregate_definition,
                    False,
                    pointer_spec.generic_arguments,
                )
            else:
                pointer_name = pointer_info[1] if pointer_info is not None else None
                pointer_depth = (
                    len(pointer_name) - len(pointer_name.rstrip("*"))
                    if pointer_name
                    else 0
                )
                if pointer_depth == 0:
                    raise CodegenError("cannot determine the dereferenced value type")
                pointee_spec = TypeSpec(
                    pointer_name[:-pointer_depth], pointer_depth - 1
                )
            return pointer, pointer.type.pointee, False, pointee_spec
        if isinstance(expression, IndexAccess):
            base_spec = self._expression_spec(expression.value)
            if base_spec is None or (
                not base_spec.is_array and base_spec.pointer_depth == 0
            ):
                raise CodegenError("indexing requires an array or pointer value")
            index, _ = self._emit_expression(
                expression.index, ir.IntType(64), "u64", True
            )
            if base_spec.is_array:
                base = self._resolve_lvalue(expression.value)
                if base is None:
                    raise CodegenError("cannot index this array expression")
                base_slot, base_type, _, _ = base
                if not isinstance(base_type, ir.ArrayType):
                    raise CodegenError("array indexing requires an array value")
                element_spec = TypeSpec(
                    base_spec.name,
                    base_spec.pointer_depth,
                    None,
                    False,
                    base_spec.is_const,
                    base_spec.is_volatile,
                    base_spec.alignment,
                    base_spec.function_return,
                    base_spec.function_parameters,
                    base_spec.aggregate_definition,
                    base_spec.is_once,
                    base_spec.generic_arguments,
                )
                slot = self.builder.gep(
                    base_slot,
                    [ir.Constant(ir.IntType(32), 0), index],
                    inbounds=True,
                )
                return slot, base_type.element, base_spec.is_volatile, element_spec
            base_value, _ = self._emit_expression(expression.value)
            if not isinstance(base_value.type, ir.PointerType):
                raise CodegenError("pointer indexing requires a pointer value")
            element_spec = TypeSpec(
                base_spec.name,
                base_spec.pointer_depth - 1,
                None,
                False,
                base_spec.is_const,
                base_spec.is_volatile,
                base_spec.alignment,
                base_spec.function_return,
                base_spec.function_parameters,
                base_spec.aggregate_definition,
                base_spec.is_once,
                base_spec.generic_arguments,
            )
            slot = self.builder.gep(base_value, [index], inbounds=True)
            return slot, base_value.type.pointee, base_spec.is_volatile, element_spec
        if not isinstance(expression, MemberAccess):
            return None

        parent = self._resolve_lvalue(expression.value)
        if parent is not None:
            parent_slot, _, _, parent_spec = parent
            aggregate_info = self._aggregate_info_for_spec(parent_spec)
            if (
                aggregate_info is not None
                and aggregate_info.kind in {"struct", "union"}
                and parent_spec.pointer_depth == 0
            ):
                for index, (field, field_type) in enumerate(aggregate_info.fields):
                    if field.name != expression.member:
                        continue
                    if aggregate_info.kind == "struct":
                        field_slot = self.builder.gep(
                            parent_slot,
                            [
                                ir.Constant(ir.IntType(32), 0),
                                ir.Constant(ir.IntType(32), index),
                            ],
                            inbounds=True,
                        )
                    else:
                        field_slot = self.builder.bitcast(
                            parent_slot, field_type.as_pointer()
                        )
                    return (
                        field_slot,
                        field_type,
                        field.type_spec.is_volatile,
                        field.type_spec,
                    )
                raise CodegenError(
                    f"type {aggregate_info.name!r} has no field {expression.member!r}"
                )

        full_name = self._expression_name(expression)
        return self.variables.get(full_name) if full_name is not None else None

    def _emit_loop_control(
        self, statement: BreakStatement | ContinueStatement, is_break: bool
    ) -> None:
        if not self._loop_targets:
            keyword = "break" if is_break else "continue"
            raise CodegenError(f"'{keyword}' can only be used inside a loop")
        continue_block, break_block = self._loop_targets[-1]
        self.builder.branch(break_block if is_break else continue_block)

    def _emit_declaration(self, declaration: VariableDeclaration) -> None:
        spec = declaration.type_spec
        if not self._scopes:
            self._scopes.append(set())
        if declaration.name in self._scopes[-1]:
            raise CodegenError(f"duplicate variable: {declaration.name}")
        if spec.name == "void" and spec.pointer_depth == 0:
            raise CodegenError("a variable cannot have type void")
        if spec.is_const and declaration.initializer is None:
            raise CodegenError(
                f"const variable {declaration.name!r} needs an initializer"
            )

        if spec.is_array and spec.array_size is None:
            if isinstance(declaration.initializer, ArrayLiteral):
                spec = TypeSpec(
                    spec.name,
                    spec.pointer_depth,
                    len(declaration.initializer.elements),
                    True,
                    spec.is_const,
                    spec.is_volatile,
                    spec.alignment,
                    spec.function_return,
                    spec.function_parameters,
                    spec.aggregate_definition,
                    spec.is_once,
                    spec.generic_arguments,
                )
            elif (
                isinstance(declaration.initializer, TextLiteral)
                and declaration.initializer.token_type == TOKEN_TYPE.STRING
            ):
                spec = TypeSpec(
                    spec.name,
                    spec.pointer_depth,
                    len(self._decode_text(declaration.initializer)),
                    True,
                    spec.is_const,
                    spec.is_volatile,
                    spec.alignment,
                    spec.function_return,
                    spec.function_parameters,
                    spec.aggregate_definition,
                    spec.is_once,
                    spec.generic_arguments,
                )
            else:
                raise CodegenError(
                    "an unsized array needs a string or array initializer"
                )

        value_type = self._value_type(spec)
        slot = self.builder.alloca(value_type, name=declaration.name)
        if spec.alignment is not None:
            slot.align = spec.alignment
        self.variables[declaration.name] = (slot, value_type, spec.is_volatile, spec)
        self._scopes[-1].add(declaration.name)

        initializer = declaration.initializer
        aggregate_info = self._aggregate_info_for_spec(spec)
        if (
            aggregate_info is not None
            and aggregate_info.kind in {"struct", "union"}
            and not spec.pointer_depth
            and not spec.is_array
        ):
            self._initialize_aggregate(slot, aggregate_info, initializer)
            return
        if initializer is None:
            return
        if spec.is_array:
            if isinstance(initializer, Cast):
                value, _ = self._emit_expression(initializer)
                if value.type != value_type:
                    raise CodegenError(
                        f"cast produced {value.type}; expected {value_type}"
                    )
                self.builder.store(value, slot, align=spec.alignment)
            else:
                self._initialize_array(slot, value_type, spec, initializer)
            return
        value = self._emit_for_type(
            initializer,
            value_type,
            unsigned=spec.name.startswith("u") or spec.name in {"usize", "bool"},
            expected_name=spec.name,
        )
        if spec.is_volatile:
            self.builder._insert(
                VolatileStore(self.builder.block, value, slot, spec.alignment)
            )
        else:
            self.builder.store(value, slot, align=spec.alignment)

    def _initialize_array(
        self,
        slot: ir.Value,
        array_type: ir.ArrayType,
        spec: TypeSpec,
        initializer: Expression,
    ) -> None:
        if (
            isinstance(initializer, TextLiteral)
            and initializer.token_type == TOKEN_TYPE.STRING
        ):
            raw = self._decode_text(initializer)
            values: tuple[Expression, ...] = tuple(
                NumberLiteral(str(byte), TOKEN_TYPE.INTEGER) for byte in raw
            )
        elif isinstance(initializer, ArrayLiteral):
            values = initializer.elements
        else:
            raise CodegenError(
                "array initializer must be a string or brace-enclosed list"
            )
        if len(values) != array_type.count:
            raise CodegenError(
                f"array {array_type.count} elements long cannot be initialized with {len(values)} elements"
            )
        element_type = array_type.element
        for index, expression in enumerate(values):
            address = self.builder.gep(
                slot,
                [ir.Constant(ir.IntType(32), 0), ir.Constant(ir.IntType(32), index)],
                inbounds=True,
            )
            value = self._emit_for_type(
                expression,
                element_type,
                unsigned=spec.name.startswith("u") or spec.name in {"usize", "bool"},
                expected_name=spec.name,
            )
            if spec.is_volatile:
                self.builder._insert(VolatileStore(self.builder.block, value, address))
            else:
                self.builder.store(value, address)

    def _initialize_aggregate(
        self,
        slot: ir.Value,
        info: AggregateInfo,
        initializer: Expression | None,
    ) -> None:
        if initializer is None:
            values: tuple[Expression, ...] = ()
        elif isinstance(initializer, StructLiteral):
            generic_name = info.name.split("<", 1)[0]
            if initializer.type_name and initializer.type_name not in {
                info.name,
                generic_name,
            }:
                raise CodegenError(
                    f"cannot initialize {info.name!r} with {initializer.type_name!r}"
                )
            if (
                initializer.type_arguments
                and initializer.type_arguments != info.generic_arguments
            ):
                raise CodegenError(
                    f"cannot initialize {info.name!r} with a different generic variant"
                )
            values = initializer.values
        elif isinstance(initializer, ArrayLiteral):
            values = initializer.elements
        else:
            value, _ = self._emit_expression(initializer)
            if value.type != info.llvm_type:
                raise CodegenError(
                    f"cannot initialize aggregate {info.name!r} with {value.type}"
                )
            self.builder.store(value, slot)
            return

        self.builder.store(ir.Constant(info.llvm_type, None), slot)
        if info.kind == "union":
            if len(values) > 1:
                raise CodegenError("a union initializer accepts at most one value")
            field, field_type = info.fields[0]
            field_expression = values[0] if values else field.initializer
            if field_expression is None:
                return
            field_slot = self.builder.bitcast(slot, field_type.as_pointer())
            self._initialize_aggregate_field(
                field_slot, field, field_type, field_expression
            )
            return

        if len(values) > len(info.fields):
            raise CodegenError(f"too many values for struct {info.name!r}")
        for index, (field, field_type) in enumerate(info.fields):
            field_expression = (
                values[index] if index < len(values) else field.initializer
            )
            field_slot = self.builder.gep(
                slot,
                [ir.Constant(ir.IntType(32), 0), ir.Constant(ir.IntType(32), index)],
                inbounds=True,
            )
            self._initialize_aggregate_field(
                field_slot, field, field_type, field_expression
            )

    def _initialize_aggregate_field(
        self,
        slot: ir.Value,
        field: VariableDeclaration,
        value_type: ir.Type,
        expression: Expression | None,
    ) -> None:
        nested = self._aggregate_info_for_spec(field.type_spec)
        if (
            nested is not None
            and nested.kind in {"struct", "union"}
            and not field.type_spec.pointer_depth
            and not field.type_spec.is_array
        ):
            self._initialize_aggregate(slot, nested, expression)
            return
        if expression is None:
            return
        if isinstance(value_type, ir.ArrayType):
            self._initialize_array(slot, value_type, field.type_spec, expression)
            return
        value = self._emit_for_type(
            expression,
            value_type,
            unsigned=field.type_spec.name.startswith("u")
            or field.type_spec.name in {"usize", "bool"},
            expected_name=self._type_name(field.type_spec),
        )
        if field.type_spec.is_volatile:
            self.builder._insert(
                VolatileStore(
                    self.builder.block, value, slot, field.type_spec.alignment
                )
            )
        else:
            self.builder.store(value, slot, align=field.type_spec.alignment)

    def _aggregate_info_for_spec(self, spec: TypeSpec) -> AggregateInfo | None:
        if spec.aggregate_definition is not None:
            return self._inline_aggregate_info(spec.aggregate_definition)
        info = self._aggregate_infos.get(spec.name)
        if info is None:
            return None
        if info.generic_parameters:
            return self._instantiate_generic_aggregate(info, spec.generic_arguments)
        if spec.generic_arguments:
            raise CodegenError(f"type {spec.name!r} is not generic")
        return info

    def _instantiate_generic_aggregate(
        self, template: AggregateInfo, arguments: tuple[TypeSpec, ...]
    ) -> AggregateInfo:
        if len(arguments) != len(template.generic_parameters):
            raise CodegenError(
                f"generic type {template.name!r} expects "
                f"{len(template.generic_parameters)} type argument(s), got {len(arguments)}"
            )
        key = (template.path, arguments)
        existing = self._generic_aggregate_variants.get(key)
        if existing is not None:
            return existing
        mapping = dict(zip(template.generic_parameters, arguments))
        definition = self._substitute_generic(template.definition, mapping)
        variant_types = tuple(self._type_key(arg) for arg in arguments)
        variant_name = f"{template.name}<{','.join(variant_types)}>"
        variant_path = (*template.path, "variant", *variant_types)
        if isinstance(definition, StructDeclaration):
            definition = replace(definition, name=variant_name, generic_parameters=())
        elif isinstance(definition, UnionDeclaration):
            definition = replace(definition, name=variant_name, generic_parameters=())
        llvm_type = self.module.context.get_identified_type(self._mangle(variant_path))
        variant = AggregateInfo(
            variant_name,
            template.kind,
            definition,
            llvm_type,
            path=variant_path,
            generic_arguments=arguments,
        )
        self._generic_aggregate_variants[key] = variant
        self._complete_aggregate(variant)
        return variant

    def _aggregate_info_for_type(self, value_type: ir.Type) -> AggregateInfo | None:
        return self._aggregate_infos_by_ir_type.get(id(value_type))

    def _type_key(self, spec: TypeSpec) -> str:
        if spec.is_function:
            parameters = ",".join(
                self._type_key(item) for item in spec.function_parameters
            )
            result = f"func_{self._type_key(spec.function_return)}_{parameters}"
        else:
            result = spec.name
        if spec.generic_arguments:
            result += "_g_" + "_".join(
                f"{len(self._type_key(item))}{self._type_key(item)}"
                for item in spec.generic_arguments
            )
        if spec.pointer_depth:
            result += f"_p{spec.pointer_depth}"
        if spec.is_array:
            result += f"_a{spec.array_size or 0}"
        return result

    def _substitute_generic(self, value, mapping: dict[str, TypeSpec]):
        if isinstance(value, TypeSpec):
            replacement = mapping.get(value.name)
            if replacement is not None and not value.generic_arguments:
                if value.is_array and replacement.is_array:
                    raise CodegenError(
                        "a generic type cannot add an array layer to an array type"
                    )
                return replace(
                    replacement,
                    pointer_depth=replacement.pointer_depth + value.pointer_depth,
                    is_array=value.is_array or replacement.is_array,
                    array_size=(
                        value.array_size if value.is_array else replacement.array_size
                    ),
                    is_const=value.is_const or replacement.is_const,
                    is_volatile=value.is_volatile or replacement.is_volatile,
                    is_once=value.is_once or replacement.is_once,
                    alignment=value.alignment or replacement.alignment,
                )
            changes = {
                item.name: self._substitute_generic(getattr(value, item.name), mapping)
                for item in fields(value)
            }
            return replace(value, **changes)
        if isinstance(value, tuple):
            return tuple(self._substitute_generic(item, mapping) for item in value)
        if isinstance(value, list):
            return [self._substitute_generic(item, mapping) for item in value]
        if is_dataclass(value):
            changes = {
                item.name: self._substitute_generic(getattr(value, item.name), mapping)
                for item in fields(value)
            }
            return replace(value, **changes)
        return value
