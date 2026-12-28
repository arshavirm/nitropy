"""Focused code-generation methods for Nitro compile-time processing."""

from __future__ import annotations

from ._codegen_common import *


class CompileTimeMixin:
    def _environment_binding(self, name: str) -> tuple[TypeSpec, Expression]:
        existing = self._env_values.get(name)
        if existing is not None:
            return existing
        try:
            definition = self._env_definitions[name]
        except KeyError as error:
            raise CodegenError(
                f"no compile-time environment value named {name!r}"
            ) from error
        if isinstance(definition, tuple):
            if len(definition) != 2:
                raise CodegenError(
                    f"environment value {name!r} must contain a type and value"
                )
            definition = f"{definition[0]}:{definition[1]}"
        try:
            parser = Parser(Lexer(definition).tokenize())
            type_spec = parser.parse_type_spec(
                allow_qualifiers=True, allow_alignment=True
            )
            parser.expect(
                TOKEN_TYPE.COLON, "':' between the environment type and value"
            )
            expression = parser.parse_expression()
            if parser.current.type != TOKEN_TYPE.EOF:
                raise CodegenError(
                    f"invalid compile-time environment value for {name!r}"
                )
        except (LexerError, ParseError) as error:
            raise CodegenError(
                f"invalid compile-time environment value for {name!r}: {error}"
            ) from error
        if type_spec.name == "void" and type_spec.pointer_depth == 0:
            raise CodegenError("a compile-time environment value cannot have type void")
        result = (type_spec, expression)
        self._env_values[name] = result
        return result

    def _target_layout(self):
        if self._target_data is None:
            try:
                self._target_data = Backend.target_data(self.target_triple)
            except Backend.BackendError as error:
                raise CodegenError(str(error)) from error
        return self._target_data

    def _include_text(self, path_text: str, module_path: tuple[str, ...]) -> str:
        program = self._source_programs.get(module_path[0]) if module_path else None
        base = (
            Path(program.source_path).parent
            if program and program.source_path
            else Path.cwd()
        )
        include_path = (base / path_text).resolve()
        try:
            return include_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            raise CodegenError(f"cannot include {path_text!r}: {error}") from error

    def _meta_value(
        self, expression: MetaValue, module_path: tuple[str, ...] | None = None
    ) -> object:
        path = module_path or self._current_module_path
        if expression.name == "module":
            return ".".join(path) if path else Path(self.module.name).stem
        if expression.name == "target":
            return self.target_triple
        if expression.name == "size":
            if expression.type_argument is None:
                raise CodegenError("$size requires a type")
            value_type = self._value_type(expression.type_argument)
            try:
                return value_type.get_abi_size(self._target_layout())
            except (AttributeError, TypeError, ValueError) as error:
                raise CodegenError(
                    f"cannot determine the size of {self._type_name(expression.type_argument)}"
                ) from error
        if expression.name in {"include", "env"}:
            if not isinstance(expression.value_argument, TextLiteral):
                raise CodegenError(f"${expression.name} requires a string literal")
            try:
                key = self._decode_text(expression.value_argument).decode("utf-8")
            except UnicodeDecodeError as error:
                raise CodegenError(
                    f"${expression.name} argument must be valid UTF-8"
                ) from error
            if expression.name == "include":
                return self._include_text(key, path)
            _, value_expression = self._environment_binding(key)
            return self._compile_time_value(value_expression, path)
        raise CodegenError(f"unsupported compile-time meta ${expression.name}")

    def _compile_time_value(
        self, expression: Expression, module_path: tuple[str, ...]
    ) -> object:
        if isinstance(expression, BooleanLiteral):
            return expression.value
        if isinstance(expression, TextLiteral):
            raw = self._decode_text(expression)
            if expression.token_type == TOKEN_TYPE.CHARACTER:
                if len(raw) != 1:
                    raise CodegenError("a character literal must encode to one byte")
                return raw[0]
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError as error:
                raise CodegenError(
                    "compile-time strings must be valid UTF-8"
                ) from error
        if isinstance(expression, NumberLiteral):
            if expression.token_type == TOKEN_TYPE.FLOAT:
                return float(expression.value)
            value = self._integer_literal_value(expression)
            if value is not None:
                return value
        if isinstance(expression, MetaValue):
            return self._meta_value(expression, module_path)
        if isinstance(expression, UnaryOperation):
            value = self._compile_time_value(expression.operand, module_path)
            if expression.operator == TOKEN_TYPE.PLUS and (
                type(value) is int or isinstance(value, float)
            ):
                return value
            if expression.operator == TOKEN_TYPE.MINUS and (
                type(value) is int or isinstance(value, float)
            ):
                return -value
            if expression.operator == TOKEN_TYPE.LOGICAL_NOT and isinstance(
                value, bool
            ):
                return not value
            if expression.operator == TOKEN_TYPE.BITWISE_NOT and type(value) is int:
                return ~value
        if isinstance(expression, BinaryOperation):
            left = self._compile_time_value(expression.left, module_path)
            right = self._compile_time_value(expression.right, module_path)
            operator = expression.operator
            comparisons = {
                TOKEN_TYPE.IS_EQUAL: lambda: left == right,
                TOKEN_TYPE.IS_NOT_EQUAL: lambda: left != right,
                TOKEN_TYPE.LESSER_THAN: lambda: left < right,
                TOKEN_TYPE.IS_LESSER_EQUAL: lambda: left <= right,
                TOKEN_TYPE.GREATER_THAN: lambda: left > right,
                TOKEN_TYPE.IS_GREATER_EQUAL: lambda: left >= right,
            }
            if operator in comparisons:
                try:
                    return comparisons[operator]()
                except TypeError as error:
                    raise CodegenError(
                        "compile-time comparison operands have incompatible types"
                    ) from error
            if operator in {
                TOKEN_TYPE.LOGICAL_AND,
                TOKEN_TYPE.LOGICAL_OR,
                TOKEN_TYPE.LOGICAL_XOR,
            }:
                if not isinstance(left, bool) or not isinstance(right, bool):
                    raise CodegenError(
                        "compile-time logical operators need bool values"
                    )
                if operator == TOKEN_TYPE.LOGICAL_AND:
                    return left and right
                if operator == TOKEN_TYPE.LOGICAL_OR:
                    return left or right
                return left != right
            numeric_left = type(left) is int or isinstance(left, float)
            numeric_right = type(right) is int or isinstance(right, float)
            if numeric_left and numeric_right:
                integer_operands = type(left) is int and type(right) is int
                if (
                    operator
                    in {
                        TOKEN_TYPE.BITWISE_AND,
                        TOKEN_TYPE.BITWISE_OR,
                        TOKEN_TYPE.BITWISE_XOR,
                        TOKEN_TYPE.LEFT_BITSHIFT,
                        TOKEN_TYPE.RIGHT_BITSHIFT,
                        TOKEN_TYPE.PERCENT,
                    }
                    and not integer_operands
                ):
                    raise CodegenError(
                        "compile-time bitwise, shift, and remainder operators need integers"
                    )

                def integer_divide(dividend: int, divisor: int) -> int:
                    quotient = abs(dividend) // abs(divisor)
                    return quotient * (-1 if (dividend < 0) != (divisor < 0) else 1)

                operations = {
                    TOKEN_TYPE.PLUS: lambda: left + right,
                    TOKEN_TYPE.MINUS: lambda: left - right,
                    TOKEN_TYPE.ASTERISK: lambda: left * right,
                    TOKEN_TYPE.SLASH: lambda: (
                        left / right
                        if not integer_operands
                        else integer_divide(left, right)
                    ),
                    TOKEN_TYPE.PERCENT: lambda: (
                        left - integer_divide(left, right) * right
                    ),
                    TOKEN_TYPE.BITWISE_AND: lambda: left & right,
                    TOKEN_TYPE.BITWISE_OR: lambda: left | right,
                    TOKEN_TYPE.BITWISE_XOR: lambda: left ^ right,
                    TOKEN_TYPE.LEFT_BITSHIFT: lambda: left << right,
                    TOKEN_TYPE.RIGHT_BITSHIFT: lambda: left >> right,
                }
                operation = operations.get(operator)
                if operation is not None:
                    try:
                        return operation()
                    except (OverflowError, ValueError, ZeroDivisionError) as error:
                        raise CodegenError(
                            f"invalid compile-time operation: {error}"
                        ) from error
        raise CodegenError("expression is not a supported compile-time value")

    def _define_statements(
        self, statement: DefineMacro, module_path: tuple[str, ...]
    ) -> tuple[Statement, ...]:
        value = self._compile_time_value(statement.condition, module_path)
        if not isinstance(value, bool):
            raise CodegenError("a #define condition must evaluate to bool")
        return statement.body.statements if value else ()

    def _source_location(
        self, node: object, module_path: tuple[str, ...]
    ) -> tuple[str | None, int | None, int | None, str | None]:
        program = self._source_programs.get(module_path[0]) if module_path else None
        if (
            program is None
            or program.source_path is None
            or program.source_text is None
        ):
            return None, None, None, None
        positions = program.source_positions or {}
        position = positions.get(id(node))
        if position is None:
            return program.source_path, None, None, None
        line = program.source_text.count("\n", 0, position) + 1
        line_start = program.source_text.rfind("\n", 0, position) + 1
        column = position - line_start + 1
        source_lines = program.source_text.splitlines()
        source_line = source_lines[line - 1] if line <= len(source_lines) else ""
        return program.source_path, line, column, source_line

    def _macro_error(
        self, statement: MessageMacro, module_path: tuple[str, ...], message: str
    ) -> CodegenError:
        location = self._source_location(statement, module_path)
        if location[1] is None:
            return CodegenError(message, location[0])
        return CodegenError(message, *location)

    def _handle_message_macro(
        self, statement: MessageMacro, module_path: tuple[str, ...]
    ) -> None:
        message = self._decode_text(statement.message).decode("utf-8")
        if statement.kind == "error":
            raise self._macro_error(statement, module_path, message)
        if id(statement) in self._handled_macro_warnings:
            return
        self._handled_macro_warnings.add(id(statement))
        source_path, line, column, _ = self._source_location(statement, module_path)
        location = source_path or ".".join(module_path)
        if line is not None and column is not None:
            location = f"{location}:{line}:{column}"
        formatted = f"{location}: {message}"
        if self._warning_handler is not None:
            self._warning_handler(formatted)
        else:
            warnings.warn(formatted, NitroCompileWarning, stacklevel=2)
