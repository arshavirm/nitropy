"""Focused code-generation methods for Nitro expressions."""

from __future__ import annotations

from .codegen_common import *


class ExpressionMixin:
    def _value_type(self, spec: TypeSpec) -> ir.Type:
        if spec.is_function:
            function_type = self._function_type(
                spec.function_return, spec.function_parameters
            )
            value_type: ir.Type = function_type.as_pointer()
            for _ in range(spec.pointer_depth):
                value_type = value_type.as_pointer()
            return value_type
        aggregate_info = self._aggregate_info_for_spec(spec)
        if aggregate_info is not None:
            if not aggregate_info.building:
                self._complete_aggregate(aggregate_info)
            if aggregate_info.llvm_type is None:
                raise CodegenError(f"type {spec.name!r} has no value representation")
            value_type = aggregate_info.llvm_type
            for _ in range(spec.pointer_depth):
                value_type = value_type.as_pointer()
            if spec.is_array:
                if spec.array_size is None:
                    raise CodegenError("array size could not be inferred")
                value_type = ir.ArrayType(value_type, spec.array_size)
            return value_type
        base_types: dict[str, ir.Type] = {
            "i8": ir.IntType(8),
            "u8": ir.IntType(8),
            "i16": ir.IntType(16),
            "u16": ir.IntType(16),
            "i32": ir.IntType(32),
            "u32": ir.IntType(32),
            "i64": ir.IntType(64),
            "u64": ir.IntType(64),
            "i128": ir.IntType(128),
            "u128": ir.IntType(128),
            "isize": ir.IntType(ctypes.sizeof(ctypes.c_void_p) * 8),
            "usize": ir.IntType(ctypes.sizeof(ctypes.c_void_p) * 8),
            "f32": ir.FloatType(),
            "f64": ir.DoubleType(),
            "bool": ir.IntType(1),
            "void": ir.IntType(8),
        }
        try:
            value_type = base_types[spec.name]
        except KeyError as error:
            raise CodegenError(f"unknown primitive type: {spec.name}") from error
        for _ in range(spec.pointer_depth):
            value_type = value_type.as_pointer()
        if spec.is_array:
            if spec.array_size is None:
                raise CodegenError("array size could not be inferred")
            value_type = ir.ArrayType(value_type, spec.array_size)
        return value_type

    def _type_name(self, spec: TypeSpec) -> str:
        aggregate_info = self._aggregate_info_for_spec(spec)
        if aggregate_info is not None and aggregate_info.kind == "enum":
            underlying_name = self._type_name(aggregate_info.underlying_spec)
            return f"{underlying_name}{'*' * spec.pointer_depth}"
        generic = (
            "<"
            + ", ".join(self._type_name(item) for item in spec.generic_arguments)
            + ">"
            if spec.generic_arguments
            else ""
        )
        array = (
            f"[{spec.array_size if spec.array_size is not None else ''}]"
            if spec.is_array
            else ""
        )
        return f"{spec.name}{generic}{'*' * spec.pointer_depth}{array}"

    @staticmethod
    def _expression_name(expression: Expression) -> str | None:
        if isinstance(expression, Identifier):
            return expression.name
        if isinstance(expression, MemberAccess):
            parent = ExpressionMixin._expression_name(expression.value)
            return f"{parent}.{expression.member}" if parent is not None else None
        return None

    @staticmethod
    def _type_size(value_type: ir.Type) -> int:
        if isinstance(value_type, ir.IntType):
            return max(1, (value_type.width + 7) // 8)
        if isinstance(value_type, ir.FloatType):
            return 4
        if isinstance(value_type, ir.DoubleType):
            return 8
        if isinstance(value_type, ir.PointerType):
            return ctypes.sizeof(ctypes.c_void_p)
        if isinstance(value_type, ir.ArrayType):
            return value_type.count * ExpressionMixin._type_size(value_type.element)
        raise CodegenError(f"cannot determine the size of cast type {value_type}")

    def _emit_cast(self, cast: Cast) -> tuple[ir.Value, bool]:
        destination_type = self._value_type(cast.target)
        destination_name = self._type_name(cast.target)

        # Integer literals have no fixed source width. Materialize an explicit
        # integer-literal cast at the destination width, with modulo behavior
        # for negative values cast to an unsigned type.
        if isinstance(destination_type, ir.IntType) and destination_type.width > 1:
            integer = self._integer_constant_expression_value(cast.operand)
            if integer is not None:
                return (
                    ir.Constant(
                        destination_type, integer % (1 << destination_type.width)
                    ),
                    False,
                )

        # Arrays are memory objects, so reinterpret their address then load the
        # destination aggregate. LLVM does not permit aggregate-to-aggregate bitcast.
        if isinstance(destination_type, ir.ArrayType):
            if not isinstance(cast.operand, (Identifier, MemberAccess)):
                raise CodegenError("an array cast requires an array variable")
            source_name = self._expression_name(cast.operand)
            try:
                slot, source_type, _, source_spec = self.variables[source_name]
            except KeyError as error:
                raise CodegenError(f"unknown variable: {source_name}") from error
            if not isinstance(source_type, ir.ArrayType):
                raise CodegenError("an array cast requires an array source")
            if self._type_size(source_type) != self._type_size(destination_type):
                raise CodegenError(
                    f"cannot reinterpret array value ({self._type_size(source_type)} bytes) "
                    f"as {destination_name} ({self._type_size(destination_type)} bytes); "
                    "source and destination must have equal byte sizes"
                )
            destination_pointer = self.builder.bitcast(
                slot, destination_type.as_pointer()
            )
            value = self.builder.load(destination_pointer)
            return value, False

        source_value, _ = self._emit_expression(cast.operand)
        source_type = source_value.type
        if isinstance(source_type, ir.ArrayType) or isinstance(
            destination_type, ir.ArrayType
        ):
            raise CodegenError("array casts require array types on both sides")
        if self._type_size(source_type) != self._type_size(destination_type):
            raise CodegenError(
                f"cannot reinterpret {source_type} ({self._type_size(source_type)} bytes) "
                f"as {destination_name} ({self._type_size(destination_type)} bytes); "
                "source and destination must have equal byte sizes"
            )
        if isinstance(source_type, ir.PointerType) != isinstance(
            destination_type, ir.PointerType
        ):
            raise CodegenError(
                "reinterpret casts cannot mix pointer and non-pointer types"
            )
        if isinstance(source_type, ir.IntType) and isinstance(
            destination_type, ir.IntType
        ):
            if source_type.width == 1 and destination_type.width > 1:
                return self.builder.zext(source_value, destination_type), False
            if destination_type.width == 1 and source_type.width > 1:
                return self.builder.trunc(source_value, destination_type), False
        try:
            value = self.builder.bitcast(source_value, destination_type)
        except (TypeError, ValueError) as error:
            raise CodegenError(
                f"cannot reinterpret {source_type} as {destination_type}"
            ) from error
        return value, isinstance(destination_type, (ir.FloatType, ir.DoubleType))

    def _emit_for_type(
        self,
        expression: Expression,
        expected: ir.Type,
        unsigned: bool = False,
        expected_name: str | None = None,
    ) -> ir.Value:
        if isinstance(expected, ir.ArrayType):
            raise CodegenError("array values must be initialized with a string or list")
        aggregate_info = self._aggregate_info_for_type(expected)
        if aggregate_info is not None:
            temporary = self.builder.alloca(expected, name="aggregate.init")
            self._initialize_aggregate(temporary, aggregate_info, expression)
            return self.builder.load(temporary)
        if expected_name == "bool":
            is_bool_expression = isinstance(expression, (BooleanLiteral, Identifier))
            is_bool_expression |= (
                isinstance(expression, Cast) and expression.target.name == "bool"
            )
            is_bool_expression |= (
                isinstance(expression, UnaryOperation)
                and expression.operator == TOKEN_TYPE.LOGICAL_NOT
            )
            is_bool_expression |= isinstance(
                expression, BinaryOperation
            ) and expression.operator in {
                TOKEN_TYPE.IS_EQUAL,
                TOKEN_TYPE.IS_NOT_EQUAL,
                TOKEN_TYPE.LESSER_THAN,
                TOKEN_TYPE.IS_LESSER_EQUAL,
                TOKEN_TYPE.GREATER_THAN,
                TOKEN_TYPE.IS_GREATER_EQUAL,
                TOKEN_TYPE.LOGICAL_AND,
                TOKEN_TYPE.LOGICAL_OR,
                TOKEN_TYPE.LOGICAL_XOR,
            }
            if not is_bool_expression:
                raise CodegenError(
                    "bool variables require a bool value or a bool-producing expression"
                )
        if isinstance(expected, ir.IntType) and isinstance(expression, NumberLiteral):
            integer = self._integer_literal_value(expression)
            if integer is not None:
                if expected_name == "bool":
                    raise CodegenError(
                        "bool variables must be initialized with true or false"
                    )
                return self._integer_constant(
                    integer, expected, unsigned, expression.value
                )
            if expression.token_type == TOKEN_TYPE.FLOAT:
                raise CodegenError(
                    "a floating-point literal cannot initialize an integer type"
                )
        if isinstance(expected, ir.IntType) and isinstance(expression, UnaryOperation):
            if expression.operator in {
                TOKEN_TYPE.PLUS,
                TOKEN_TYPE.MINUS,
            } and isinstance(expression.operand, NumberLiteral):
                integer = self._integer_literal_value(expression.operand)
                if integer is not None:
                    if expression.operator == TOKEN_TYPE.MINUS:
                        integer = -integer
                    return self._integer_constant(
                        integer, expected, unsigned, str(integer)
                    )
        if isinstance(expected, (ir.FloatType, ir.DoubleType)) and isinstance(
            expression, NumberLiteral
        ):
            if expression.token_type == TOKEN_TYPE.FLOAT:
                return ir.Constant(expected, float(expression.value))
            integer = self._integer_literal_value(expression)
            if integer is not None:
                raise CodegenError(
                    "an integer literal cannot initialize a floating-point type"
                )
        if isinstance(expected, (ir.FloatType, ir.DoubleType)) and isinstance(
            expression, TextLiteral
        ):
            raise CodegenError(
                "a character literal cannot initialize a floating-point type"
            )
        if isinstance(expression, NullLiteral):
            if not isinstance(expected, ir.PointerType):
                raise CodegenError("null can only initialize a pointer")
            return ir.Constant(expected, None)
        if (
            isinstance(expression, TextLiteral)
            and expression.token_type == TOKEN_TYPE.STRING
        ):
            value = self._emit_string_pointer(expression)
            return self._coerce(value, expected, expected_name=expected_name)
        value, _ = self._emit_expression(
            expression,
            expected_type=expected,
            expected_name=expected_name,
            expected_unsigned=unsigned,
        )
        return self._coerce(value, expected, expected_name=expected_name)

    @staticmethod
    def _integer_literal_value(expression: NumberLiteral) -> int | None:
        if expression.token_type not in _INTEGER_TOKENS:
            return None
        return int(expression.value, _BASES[expression.token_type])

    @staticmethod
    def _integer_constant_expression_value(expression: Expression) -> int | None:
        if isinstance(expression, NumberLiteral):
            return ExpressionMixin._integer_literal_value(expression)
        if isinstance(expression, UnaryOperation) and isinstance(
            expression.operand, NumberLiteral
        ):
            value = ExpressionMixin._integer_literal_value(expression.operand)
            if value is None:
                return None
            if expression.operator == TOKEN_TYPE.MINUS:
                return -value
            if expression.operator == TOKEN_TYPE.PLUS:
                return value
        return None

    @staticmethod
    def _integer_constant(
        value: int, expected: ir.IntType, unsigned: bool, spelling: str
    ) -> ir.Constant:
        minimum = 0 if unsigned else -(1 << (expected.width - 1))
        maximum = (
            (1 << expected.width) - 1 if unsigned else (1 << (expected.width - 1)) - 1
        )
        if not minimum <= value <= maximum:
            raise CodegenError(
                f"integer literal {spelling} does not fit in the destination type"
            )
        return ir.Constant(expected, value)

    def _coerce(
        self,
        value: ir.Value,
        expected: ir.Type,
        source_name: str | None = None,
        expected_name: str | None = None,
    ) -> ir.Value:
        if value.type == expected:
            return value
        if isinstance(expected, ir.PointerType):
            if isinstance(value.type, ir.PointerType):
                return self.builder.bitcast(value, expected)
            raise CodegenError(f"cannot convert {value.type} to {expected}")
        if isinstance(value.type, ir.PointerType):
            raise CodegenError(f"cannot convert {value.type} to {expected}")
        if isinstance(expected, ir.IntType) and isinstance(value.type, ir.IntType):
            if value.type.width < expected.width:
                if (
                    source_name
                    and expected_name
                    and not self._integer_names_compatible(source_name, expected_name)
                ):
                    raise CodegenError(
                        f"cannot convert {source_name} to {expected_name}: signedness or width differs"
                    )
                if source_name and source_name.startswith("u"):
                    return self.builder.zext(value, expected)
                return self.builder.sext(value, expected)
            if value.type.width > expected.width:
                if (
                    source_name
                    and expected_name
                    and not self._integer_names_compatible(source_name, expected_name)
                ):
                    raise CodegenError(
                        f"cannot convert {source_name} to {expected_name}: signedness or width differs"
                    )
                return self.builder.trunc(value, expected)
            return value
        if isinstance(expected, (ir.FloatType, ir.DoubleType)):
            if isinstance(value.type, ir.IntType):
                if source_name and (
                    source_name.startswith("u") or source_name == "usize"
                ):
                    return self.builder.uitofp(value, expected)
                return self.builder.sitofp(value, expected)
            if isinstance(value.type, (ir.FloatType, ir.DoubleType)):
                if isinstance(value.type, ir.DoubleType) and isinstance(
                    expected, ir.FloatType
                ):
                    return self.builder.fptrunc(value, expected)
                if isinstance(value.type, ir.FloatType) and isinstance(
                    expected, ir.DoubleType
                ):
                    return self.builder.fpext(value, expected)
                return value
        if isinstance(expected, ir.IntType) and isinstance(
            value.type, (ir.FloatType, ir.DoubleType)
        ):
            if expected_name and (
                expected_name.startswith("u") or expected_name == "usize"
            ):
                return self.builder.fptoui(value, expected)
            return self.builder.fptosi(value, expected)
        raise CodegenError(f"cannot convert {value.type} to {expected}")

    @staticmethod
    def _integer_names_compatible(source: str, destination: str) -> bool:
        def shape(name: str) -> tuple[str, int] | None:
            if name == "bool":
                return ("bool", 1)
            if name in {"isize", "usize"}:
                return (
                    "unsigned" if name == "usize" else "signed",
                    ctypes.sizeof(ctypes.c_void_p) * 8,
                )
            if len(name) >= 2 and name[0] in "iu" and name[1:].isdigit():
                return ("unsigned" if name[0] == "u" else "signed", int(name[1:]))
            return None

        return shape(source) == shape(destination)

    def _validate_value_type(
        self,
        source_name: str,
        source_type: ir.Type,
        destination_name: str | None,
        destination_type: ir.Type,
    ) -> None:
        if destination_name is None:
            return
        source_is_float = isinstance(source_type, (ir.FloatType, ir.DoubleType))
        destination_is_float = isinstance(
            destination_type, (ir.FloatType, ir.DoubleType)
        )
        source_is_integer = isinstance(source_type, ir.IntType)
        destination_is_integer = isinstance(destination_type, ir.IntType)
        if (
            source_is_float != destination_is_float
            or source_is_integer != destination_is_integer
        ):
            raise CodegenError(
                f"cannot use {source_name} value where {destination_name} is required"
            )
        if isinstance(source_type, ir.IntType) and isinstance(
            destination_type, ir.IntType
        ):
            if not self._integer_names_compatible(source_name, destination_name):
                raise CodegenError(
                    f"cannot use {source_name} value where {destination_name} is required; "
                    "integer signedness and bit width must match"
                )
        elif isinstance(source_type, ir.PointerType) and isinstance(
            destination_type, ir.PointerType
        ):
            if source_type != destination_type and "void" not in {
                source_name,
                destination_name,
            }:
                raise CodegenError(
                    f"cannot use {source_name} pointer where {destination_name} is required"
                )

    def _expression_is_float(self, expression: Expression) -> bool:
        if isinstance(expression, NumberLiteral):
            return expression.token_type == TOKEN_TYPE.FLOAT
        if isinstance(expression, UnaryOperation):
            return self._expression_is_float(expression.operand)
        if isinstance(expression, BinaryOperation):
            return self._expression_is_float(
                expression.left
            ) or self._expression_is_float(expression.right)
        return False

    def _expression_spec(self, expression: Expression) -> TypeSpec | None:
        if isinstance(expression, Identifier):
            item = self.variables.get(expression.name)
            return item[3] if item is not None else None
        if isinstance(expression, Call):
            name = self._expression_name(expression.callee)
            if expression.type_arguments:
                generic = self.generic_functions.get(name)
                if generic is None:
                    return None
                path, template = generic
                return self._instantiate_generic_function(
                    path, template, expression.type_arguments
                ).return_type
            symbol = self.functions.get(name)
            if symbol is not None:
                return symbol.return_type
            variable = self.variables.get(name)
            return (
                variable[3].function_return
                if variable and variable[3].is_function
                else None
            )
        if (
            isinstance(expression, UnaryOperation)
            and expression.operator == TOKEN_TYPE.ASTERISK
        ):
            pointer_spec = self._expression_spec(expression.operand)
            if pointer_spec is not None and pointer_spec.pointer_depth > 0:
                return TypeSpec(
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
            pointer_info = self._infer_expression_type(expression.operand)
            pointer_name = pointer_info[1] if pointer_info is not None else None
            pointer_depth = (
                len(pointer_name) - len(pointer_name.rstrip("*")) if pointer_name else 0
            )
            if pointer_depth == 0:
                return None
            return TypeSpec(pointer_name[:-pointer_depth], pointer_depth - 1)
        if isinstance(expression, AddressOf):
            value_spec = self._expression_spec(expression.operand)
            if value_spec is None:
                return None
            return TypeSpec(
                value_spec.name,
                value_spec.pointer_depth + 1,
                value_spec.array_size,
                value_spec.is_array,
                False,
                False,
                None,
                value_spec.function_return,
                value_spec.function_parameters,
                value_spec.aggregate_definition,
                False,
                value_spec.generic_arguments,
            )
        if isinstance(expression, MemberAccess):
            parent_spec = self._expression_spec(expression.value)
            if parent_spec is not None:
                info = self._aggregate_info_for_spec(parent_spec)
                if (
                    info is not None
                    and info.kind in {"struct", "union"}
                    and parent_spec.pointer_depth == 0
                ):
                    for field, _ in info.fields:
                        if field.name == expression.member:
                            return field.type_spec
            full_name = self._expression_name(expression)
            item = self.variables.get(full_name) if full_name is not None else None
            return item[3] if item is not None else None
        if isinstance(expression, IndexAccess):
            base = self._expression_spec(expression.value)
            if base is None:
                return None
            if base.is_array:
                return TypeSpec(
                    base.name,
                    base.pointer_depth,
                    None,
                    False,
                    base.is_const,
                    base.is_volatile,
                    base.alignment,
                    base.function_return,
                    base.function_parameters,
                    base.aggregate_definition,
                    base.is_once,
                    base.generic_arguments,
                )
            if base.pointer_depth > 0:
                return TypeSpec(
                    base.name,
                    base.pointer_depth - 1,
                    None,
                    False,
                    base.is_const,
                    base.is_volatile,
                    base.alignment,
                    base.function_return,
                    base.function_parameters,
                    base.aggregate_definition,
                    base.is_once,
                    base.generic_arguments,
                )
            return None
        return None

    def _infer_expression_type(
        self, expression: Expression
    ) -> tuple[ir.Type, str | None] | None:
        if isinstance(expression, Call):
            name = self._expression_name(expression.callee)
            symbol = self.functions.get(name)
            if expression.type_arguments:
                generic = self.generic_functions.get(name)
                if generic is None:
                    raise CodegenError(f"unknown generic function: {name}")
                path, template = generic
                symbol = self._instantiate_generic_function(
                    path, template, expression.type_arguments
                )
            if symbol is not None:
                spec = symbol.return_type
                if spec.name == "void" and not spec.pointer_depth:
                    return None
                return self._value_type(spec), self._type_name(spec)
            variable = self.variables.get(name)
            if variable is not None and variable[3].is_function:
                spec = variable[3].function_return
                if spec.name == "void" and not spec.pointer_depth:
                    return None
                return self._value_type(spec), self._type_name(spec)
            return None
        if isinstance(expression, (NumberLiteral, TextLiteral)):
            if (
                isinstance(expression, TextLiteral)
                and expression.token_type == TOKEN_TYPE.STRING
            ):
                return ir.IntType(8).as_pointer(), None
            return None
        if isinstance(expression, BooleanLiteral):
            return ir.IntType(1), "bool"
        if isinstance(expression, NullLiteral):
            return ir.IntType(8).as_pointer(), None
        if isinstance(expression, MetaValue):
            if expression.name == "size":
                return self._value_type(TypeSpec("usize")), "usize"
            if expression.name == "env":
                if expression.value_argument is None:
                    raise CodegenError("$env requires a string key")
                key = self._decode_text(expression.value_argument).decode("utf-8")
                spec, _ = self._environment_binding(key)
                return self._value_type(spec), self._type_name(spec)
            return ir.IntType(8).as_pointer(), None
        if isinstance(expression, StructLiteral):
            info = self._aggregate_info_for_spec(
                TypeSpec(
                    expression.type_name or "",
                    generic_arguments=expression.type_arguments,
                )
            )
            if info is None:
                raise CodegenError(
                    f"unknown struct type in initializer: {expression.type_name!r}"
                )
            self._complete_aggregate(info)
            return info.llvm_type, self._type_name(
                TypeSpec(
                    expression.type_name or "",
                    generic_arguments=expression.type_arguments,
                )
            )
        if isinstance(expression, IndexAccess):
            spec = self._expression_spec(expression)
            if spec is None:
                raise CodegenError("indexing requires an array or pointer value")
            return self._value_type(spec), self._type_name(spec)
        if isinstance(expression, (Identifier, MemberAccess)):
            name = self._expression_name(expression)
            enum_value = self._enum_values.get(name)
            if enum_value is not None:
                return enum_value[0].type, enum_value[1]
            function_symbol = self.functions.get(name)
            if function_symbol is not None:
                return function_symbol.function.function_type.as_pointer(), "func"
            if isinstance(expression, MemberAccess):
                member_spec = self._expression_spec(expression)
                if member_spec is not None:
                    return self._value_type(member_spec), self._type_name(member_spec)
            try:
                _, value_type, _, spec = self.variables[name]
            except KeyError as error:
                raise CodegenError(
                    f"unknown variable or module member: {name}"
                ) from error
            return value_type, self._type_name(spec)
        if isinstance(expression, AddressOf) and isinstance(
            expression.operand, (Identifier, MemberAccess, IndexAccess)
        ):
            spec = self._expression_spec(expression.operand)
            if spec is None:
                raise CodegenError(
                    f"unknown variable or field: {self._expression_name(expression.operand)}"
                )
            return self._value_type(spec).as_pointer(), f"{self._type_name(spec)}*"
        if (
            isinstance(expression, AddressOf)
            and isinstance(expression.operand, UnaryOperation)
            and expression.operand.operator == TOKEN_TYPE.ASTERISK
        ):
            return self._infer_expression_type(expression.operand.operand)
        if isinstance(expression, Cast):
            return self._value_type(expression.target), self._type_name(
                expression.target
            )
        if isinstance(expression, UnaryOperation):
            if expression.operator == TOKEN_TYPE.ASTERISK:
                pointer_info = self._infer_expression_type(expression.operand)
                if pointer_info is None or not isinstance(
                    pointer_info[0], ir.PointerType
                ):
                    raise CodegenError("cannot dereference a non-pointer value")
                return pointer_info[0].pointee, (pointer_info[1] or "")[:-1]
            if expression.operator == TOKEN_TYPE.LOGICAL_NOT:
                return ir.IntType(1), "bool"
            return self._infer_expression_type(expression.operand)
        if isinstance(expression, BinaryOperation):
            directive = self._operator_directive_for(expression)
            if directive is not None:
                return self._value_type(directive.return_type), self._type_name(
                    directive.return_type
                )
            if expression.operator in {
                TOKEN_TYPE.IS_EQUAL,
                TOKEN_TYPE.IS_NOT_EQUAL,
                TOKEN_TYPE.LESSER_THAN,
                TOKEN_TYPE.IS_LESSER_EQUAL,
                TOKEN_TYPE.GREATER_THAN,
                TOKEN_TYPE.IS_GREATER_EQUAL,
                TOKEN_TYPE.LOGICAL_AND,
                TOKEN_TYPE.LOGICAL_OR,
                TOKEN_TYPE.LOGICAL_XOR,
            }:
                return ir.IntType(1), "bool"
            left = self._infer_expression_type(expression.left)
            right = self._infer_expression_type(expression.right)
            if left is None and right is None:
                return None
            if left is None:
                return right
            if right is None:
                return left
            if isinstance(left[0], (ir.FloatType, ir.DoubleType)) and isinstance(
                right[0], (ir.FloatType, ir.DoubleType)
            ):
                if isinstance(left[0], ir.DoubleType) or isinstance(
                    right[0], ir.DoubleType
                ):
                    return ir.DoubleType(), "f64"
                return ir.FloatType(), "f32"
            if left[0] == right[0] and (
                left[1] == right[1]
                or self._integer_names_compatible(left[1] or "", right[1] or "")
            ):
                return left
            raise CodegenError(
                f"operator operands have incompatible types {left[1]} and {right[1]}"
            )
        return None

    def _common_binary_type(
        self, expression: BinaryOperation
    ) -> tuple[ir.Type, str | None]:
        left_info = self._infer_expression_type(expression.left)
        right_info = self._infer_expression_type(expression.right)
        if (
            isinstance(expression.left, NullLiteral)
            and right_info
            and isinstance(right_info[0], ir.PointerType)
        ):
            return right_info
        if (
            isinstance(expression.right, NullLiteral)
            and left_info
            and isinstance(left_info[0], ir.PointerType)
        ):
            return left_info
        if left_info is None and right_info is None:
            if self._expression_is_float(expression):
                return ir.DoubleType(), "f64"
            return ir.IntType(64), "i64"
        if left_info is None:
            return right_info
        if right_info is None:
            return left_info
        left_type, left_name = left_info
        right_type, right_name = right_info
        if isinstance(left_type, ir.PointerType) and isinstance(
            right_type, ir.PointerType
        ):
            if left_type != right_type:
                raise CodegenError(
                    f"operator operands have incompatible types {left_type} and {right_type}"
                )
            return left_type, left_name
        if isinstance(left_type, (ir.FloatType, ir.DoubleType)) and isinstance(
            right_type, (ir.FloatType, ir.DoubleType)
        ):
            if isinstance(left_type, ir.DoubleType) or isinstance(
                right_type, ir.DoubleType
            ):
                return ir.DoubleType(), "f64"
            return ir.FloatType(), "f32"
        if left_type == right_type and (
            left_name == right_name
            or self._integer_names_compatible(left_name or "", right_name or "")
        ):
            return left_type, left_name
        raise CodegenError(
            f"operator operands have incompatible types {left_name} and {right_name}"
        )

    def _operator_directive_for(
        self, expression: BinaryOperation
    ) -> FunctionSymbol | None:
        if expression.operator not in {
            TOKEN_TYPE.PLUS,
            TOKEN_TYPE.MINUS,
            TOKEN_TYPE.ASTERISK,
            TOKEN_TYPE.SLASH,
            TOKEN_TYPE.PERCENT,
        }:
            return None
        left_info = self._infer_expression_type(expression.left)
        right_info = self._infer_expression_type(expression.right)
        matches = []
        for (
            operator,
            left_name,
            right_name,
        ), directive in self._operator_directives.items():
            if operator != expression.operator:
                continue
            declaration = directive.declaration
            if not isinstance(declaration, FunctionDeclaration):
                continue
            left_spec = declaration.parameters[0].type_spec
            right_spec = declaration.parameters[1].type_spec
            if not self._directive_operand_matches(
                expression.left, left_info, left_name, left_spec
            ):
                continue
            if not self._directive_operand_matches(
                expression.right, right_info, right_name, right_spec
            ):
                continue
            matches.append(directive)
        if len(matches) > 1:
            raise CodegenError(
                f"ambiguous @{expression.operator.name.lower()} directive for operands"
            )
        return matches[0] if matches else None

    @staticmethod
    def _directive_operand_matches(
        expression: Expression,
        inferred: tuple[ir.Type, str | None] | None,
        declared_name: str,
        declared_spec: TypeSpec,
    ) -> bool:
        if inferred is not None:
            return inferred[1] == declared_name
        if declared_spec.name not in {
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
        }:
            return False
        if isinstance(expression, BooleanLiteral):
            return declared_spec.name == "bool"
        if isinstance(expression, NumberLiteral):
            if expression.token_type == TOKEN_TYPE.FLOAT:
                return declared_spec.name in {"f32", "f64"}
            return declared_spec.name != "bool"
        if isinstance(expression, TextLiteral):
            return expression.token_type == TOKEN_TYPE.CHARACTER
        return (
            isinstance(expression, UnaryOperation)
            and expression.operator in {TOKEN_TYPE.PLUS, TOKEN_TYPE.MINUS}
            and isinstance(expression.operand, NumberLiteral)
            and (
                declared_spec.name in {"f32", "f64"}
                if expression.operand.token_type == TOKEN_TYPE.FLOAT
                else declared_spec.name != "bool"
            )
        )

    def _emit_operator_directive(
        self,
        expression: BinaryOperation,
        directive: FunctionSymbol,
        expected_type: ir.Type | None,
        expected_name: str | None,
    ) -> tuple[ir.Value, bool]:
        declaration = directive.declaration
        if not isinstance(declaration, FunctionDeclaration):
            raise CodegenError("invalid internal arithmetic directive")
        left_spec = declaration.parameters[0].type_spec
        right_spec = declaration.parameters[1].type_spec
        left_value = self._emit_for_type(
            expression.left,
            self._value_type(left_spec),
            unsigned=left_spec.name.startswith("u")
            or left_spec.name in {"usize", "bool"},
            expected_name=self._type_name(left_spec),
        )
        right_value = self._emit_for_type(
            expression.right,
            self._value_type(right_spec),
            unsigned=right_spec.name.startswith("u")
            or right_spec.name in {"usize", "bool"},
            expected_name=self._type_name(right_spec),
        )
        result = self.builder.call(directive.function, (left_value, right_value))
        result_name = self._type_name(directive.return_type)
        if expected_type is not None and result.type != expected_type:
            self._validate_value_type(
                result_name, result.type, expected_name, expected_type
            )
            result = self._coerce(result, expected_type, result_name, expected_name)
        return result, isinstance(result.type, (ir.FloatType, ir.DoubleType))

    def _emit_logical_binary(
        self, expression: BinaryOperation
    ) -> tuple[ir.Value, bool]:
        left, _ = self._emit_expression(expression.left, ir.IntType(1), "bool")
        if expression.operator == TOKEN_TYPE.LOGICAL_XOR:
            right, _ = self._emit_expression(expression.right, ir.IntType(1), "bool")
            return self.builder.xor(left, right), False

        function = self.builder.function
        left_block = self.builder.block
        right_block = function.append_basic_block("logic.rhs")
        end_block = function.append_basic_block("logic.end")
        if expression.operator == TOKEN_TYPE.LOGICAL_AND:
            self.builder.cbranch(left, right_block, end_block)
            short_value = ir.Constant(ir.IntType(1), 0)
        else:
            self.builder.cbranch(left, end_block, right_block)
            short_value = ir.Constant(ir.IntType(1), 1)
        self.builder.position_at_end(right_block)
        right, _ = self._emit_expression(expression.right, ir.IntType(1), "bool")
        right_end = self.builder.block
        self.builder.branch(end_block)
        self.builder.position_at_end(end_block)
        result = self.builder.phi(ir.IntType(1), name="logic.result")
        result.add_incoming(short_value, left_block)
        result.add_incoming(right, right_end)
        return result, False

    def _emit_comparison(self, expression: BinaryOperation) -> tuple[ir.Value, bool]:
        left_info = self._infer_expression_type(expression.left)
        right_info = self._infer_expression_type(expression.right)
        if (
            left_info
            and right_info
            and isinstance(left_info[0], ir.PointerType)
            and isinstance(right_info[0], ir.PointerType)
        ):
            if expression.operator not in {
                TOKEN_TYPE.IS_EQUAL,
                TOKEN_TYPE.IS_NOT_EQUAL,
            }:
                raise CodegenError("ordered comparisons are not supported for pointers")
        value_type, value_name = self._common_binary_type(expression)
        unsigned = bool(
            value_name and (value_name.startswith("u") or value_name == "usize")
        )
        left, _ = self._emit_expression(
            expression.left, value_type, value_name, unsigned
        )
        right, _ = self._emit_expression(
            expression.right, value_type, value_name, unsigned
        )
        if left.type != right.type:
            raise CodegenError(
                f"operator operands have different types {left.type} and {right.type}"
            )
        predicates = {
            TOKEN_TYPE.IS_EQUAL: "==",
            TOKEN_TYPE.IS_NOT_EQUAL: "!=",
            TOKEN_TYPE.LESSER_THAN: "<",
            TOKEN_TYPE.IS_LESSER_EQUAL: "<=",
            TOKEN_TYPE.GREATER_THAN: ">",
            TOKEN_TYPE.IS_GREATER_EQUAL: ">=",
        }
        predicate = predicates[expression.operator]
        if isinstance(left.type, (ir.FloatType, ir.DoubleType)):
            float_predicates = {
                "==": "==",
                "!=": "!=",
                "<": "<",
                "<=": "<=",
                ">": ">",
                ">=": ">=",
            }
            if predicate == "!=":
                return (
                    self.builder.fcmp_unordered(
                        float_predicates[predicate], left, right
                    ),
                    False,
                )
            return (
                self.builder.fcmp_ordered(float_predicates[predicate], left, right),
                False,
            )
        if isinstance(left.type, ir.PointerType):
            return self.builder.icmp_unsigned(predicate, left, right), False
        if not isinstance(left.type, ir.IntType):
            raise CodegenError(f"cannot compare values of type {left.type}")
        if unsigned:
            return self.builder.icmp_unsigned(predicate, left, right), False
        return self.builder.icmp_signed(predicate, left, right), False

    def _emit_expression(
        self,
        expression: Expression,
        expected_type: ir.Type | None = None,
        expected_name: str | None = None,
        expected_unsigned: bool = False,
    ) -> tuple[ir.Value, bool]:
        if isinstance(expression, MetaValue):
            if expression.name == "env":
                if expression.value_argument is None:
                    raise CodegenError("$env requires a string key")
                key = self._decode_text(expression.value_argument).decode("utf-8")
                spec, value_expression = self._environment_binding(key)
                value_type = self._value_type(spec)
                value = self._emit_for_type(
                    value_expression,
                    value_type,
                    unsigned=spec.name.startswith("u")
                    or spec.name in {"usize", "bool"},
                    expected_name=self._type_name(spec),
                )
                value_name = self._type_name(spec)
            else:
                compile_time_value = self._meta_value(expression)
                if isinstance(compile_time_value, str):
                    literal = TextLiteral(
                        json.dumps(compile_time_value, ensure_ascii=True),
                        TOKEN_TYPE.STRING,
                    )
                    value, _ = self._emit_expression(literal)
                    value_name = "u8*"
                elif isinstance(compile_time_value, bool):
                    value = ir.Constant(ir.IntType(1), int(compile_time_value))
                    value_name = "bool"
                elif isinstance(compile_time_value, int):
                    value_type = self._value_type(TypeSpec("usize"))
                    value = ir.Constant(value_type, compile_time_value)
                    value_name = "usize"
                else:
                    raise CodegenError("unsupported compile-time meta value")
            if expected_type is not None and value.type != expected_type:
                self._validate_value_type(
                    value_name, value.type, expected_name, expected_type
                )
                value = self._coerce(value, expected_type, value_name, expected_name)
            return value, isinstance(value.type, (ir.FloatType, ir.DoubleType))
        if isinstance(expression, Call):
            value = self._emit_call(expression)
            if value is None:
                raise CodegenError("a void function call cannot be used as a value")
            if expected_type is not None and value.type != expected_type:
                value = self._coerce(value, expected_type, expected_name=expected_name)
            return value, isinstance(value.type, (ir.FloatType, ir.DoubleType))
        if isinstance(expression, NumberLiteral):
            if expected_type is not None:
                return self._emit_for_type(
                    expression, expected_type, expected_unsigned, expected_name
                ), isinstance(expected_type, (ir.FloatType, ir.DoubleType))
            return self._emit_number(expression)
        if isinstance(expression, BooleanLiteral):
            value = ir.Constant(ir.IntType(1), int(expression.value))
            if expected_type is not None and (
                not isinstance(expected_type, ir.IntType) or expected_type.width != 1
            ):
                raise CodegenError("boolean values can only initialize bool values")
            return (
                (self._coerce(value, expected_type, expected_name=expected_name), False)
                if expected_type
                else (value, False)
            )
        if isinstance(expression, TextLiteral):
            if expression.token_type == TOKEN_TYPE.CHARACTER:
                if isinstance(expected_type, (ir.FloatType, ir.DoubleType)):
                    raise CodegenError(
                        "a character literal cannot initialize a floating-point type"
                    )
                raw = self._decode_text(expression)
                if len(raw) != 1:
                    raise CodegenError(
                        "a character literal must encode to exactly one byte"
                    )
                value = ir.Constant(ir.IntType(8), raw[0])
                return (
                    (
                        self._coerce(value, expected_type, expected_name=expected_name),
                        False,
                    )
                    if expected_type
                    else (value, False)
                )
            value = self._emit_string_pointer(expression)
            return (
                (self._coerce(value, expected_type, expected_name=expected_name), False)
                if expected_type
                else (value, False)
            )
        if isinstance(expression, NullLiteral):
            if expected_type is not None and not isinstance(
                expected_type, ir.PointerType
            ):
                raise CodegenError("null can only initialize a pointer")
            value = (
                ir.Constant(expected_type, None)
                if isinstance(expected_type, ir.PointerType)
                else ir.Constant(ir.IntType(8).as_pointer(), None)
            )
            return (value, False)
        if isinstance(expression, StructLiteral):
            info = self._aggregate_info_for_spec(
                TypeSpec(
                    expression.type_name or "",
                    generic_arguments=expression.type_arguments,
                )
            )
            if info is None or info.kind not in {"struct", "union"}:
                raise CodegenError(
                    f"unknown aggregate type in initializer: {expression.type_name!r}"
                )
            self._complete_aggregate(info)
            temporary = self.builder.alloca(info.llvm_type, name="struct.init")
            self._initialize_aggregate(temporary, info, expression)
            return self.builder.load(temporary), False
        if isinstance(expression, Cast):
            value, is_float = self._emit_cast(expression)
            if expected_type is not None and value.type != expected_type:
                raise CodegenError(
                    f"cast type {value.type} does not match expected type {expected_type}"
                )
            return value, is_float
        if isinstance(expression, (Identifier, MemberAccess)):
            name = self._expression_name(expression)
            enum_value = self._enum_values.get(name)
            if enum_value is not None:
                value = enum_value[0]
                if expected_type is not None and value.type != expected_type:
                    value = self._coerce(
                        value, expected_type, enum_value[1], expected_name
                    )
                return value, False
            function_symbol = self.functions.get(name)
            if function_symbol is not None:
                value = function_symbol.function
                if expected_type is not None and value.type != expected_type:
                    value = self._coerce(
                        value, expected_type, expected_name=expected_name
                    )
                return value, False
            lvalue = self._resolve_lvalue(expression)
            if lvalue is None:
                raise CodegenError(f"unknown variable or module member: {name}")
            slot, value_type, is_volatile, spec = lvalue
            if isinstance(value_type, ir.ArrayType):
                raise CodegenError(
                    "array values can only be used in array casts or initializers"
                )
            if expected_type is not None:
                self._validate_value_type(
                    self._type_name(spec), value_type, expected_name, expected_type
                )
            value = self._load_variable(slot, spec)
            if expected_type is not None:
                value = self._coerce(
                    value, expected_type, self._type_name(spec), expected_name
                )
            return value, isinstance(value_type, (ir.FloatType, ir.DoubleType))
        if isinstance(expression, IndexAccess):
            lvalue = self._resolve_lvalue(expression)
            if lvalue is None:
                raise CodegenError("indexing requires an array or pointer value")
            slot, value_type, _, spec = lvalue
            if isinstance(value_type, ir.ArrayType):
                raise CodegenError("indexed values cannot be arrays")
            value = self._load_variable(slot, spec)
            if expected_type is not None:
                self._validate_value_type(
                    self._type_name(spec), value_type, expected_name, expected_type
                )
                value = self._coerce(
                    value, expected_type, self._type_name(spec), expected_name
                )
            return value, isinstance(value_type, (ir.FloatType, ir.DoubleType))
        if isinstance(expression, AddressOf):
            if (
                isinstance(expression.operand, UnaryOperation)
                and expression.operand.operator == TOKEN_TYPE.ASTERISK
            ):
                pointer, _ = self._emit_expression(expression.operand.operand)
                return (
                    (
                        self._coerce(
                            pointer, expected_type, expected_name=expected_name
                        ),
                        False,
                    )
                    if expected_type
                    else (pointer, False)
                )
            if not isinstance(
                expression.operand, (Identifier, MemberAccess, IndexAccess)
            ):
                raise CodegenError(
                    "address-of requires a variable or dereferenced pointer"
                )
            lvalue = self._resolve_lvalue(expression.operand)
            if lvalue is None:
                raise CodegenError(
                    f"unknown variable or field: {self._expression_name(expression.operand)}"
                )
            slot, _, _, _ = lvalue
            return (
                (self._coerce(slot, expected_type, expected_name=expected_name), False)
                if expected_type
                else (slot, False)
            )
        if isinstance(expression, UnaryOperation):
            if expression.operator == TOKEN_TYPE.ASTERISK:
                lvalue = self._resolve_lvalue(expression)
                if lvalue is None:
                    raise CodegenError("dereference does not refer to a value")
                slot, value_type, is_volatile, spec = lvalue
                if isinstance(value_type, ir.ArrayType):
                    raise CodegenError(
                        "array values can only be used in array casts or initializers"
                    )
                value = self._load_variable(slot, spec)
                if expected_type is not None:
                    self._validate_value_type(
                        self._type_name(spec), value_type, expected_name, expected_type
                    )
                    value = self._coerce(
                        value, expected_type, self._type_name(spec), expected_name
                    )
                return value, isinstance(value.type, (ir.FloatType, ir.DoubleType))
            if expression.operator == TOKEN_TYPE.LOGICAL_NOT:
                value, _ = self._emit_expression(
                    expression.operand, ir.IntType(1), "bool"
                )
                return self.builder.not_(value), False
            if isinstance(expected_type, ir.IntType) and isinstance(
                expression.operand, NumberLiteral
            ):
                integer = self._integer_literal_value(expression.operand)
                if integer is not None:
                    if expression.operator == TOKEN_TYPE.MINUS:
                        integer = -integer
                    return (
                        self._integer_constant(
                            integer, expected_type, expected_unsigned, str(integer)
                        ),
                        False,
                    )
            value, is_float = self._emit_expression(
                expression.operand, expected_type, expected_name, expected_unsigned
            )
            if expression.operator == TOKEN_TYPE.PLUS:
                return value, is_float
            if expression.operator == TOKEN_TYPE.MINUS:
                if is_float:
                    return self.builder.fsub(ir.Constant(value.type, 0.0), value), True
                return self.builder.sub(ir.Constant(value.type, 0), value), False
            raise CodegenError(f"unsupported unary operator: {expression.operator}")
        if isinstance(expression, BinaryOperation):
            directive = self._operator_directive_for(expression)
            if directive is not None:
                return self._emit_operator_directive(
                    expression, directive, expected_type, expected_name
                )
            if expression.operator in {
                TOKEN_TYPE.LOGICAL_AND,
                TOKEN_TYPE.LOGICAL_OR,
                TOKEN_TYPE.LOGICAL_XOR,
            }:
                return self._emit_logical_binary(expression)
            if expression.operator in {
                TOKEN_TYPE.IS_EQUAL,
                TOKEN_TYPE.IS_NOT_EQUAL,
                TOKEN_TYPE.LESSER_THAN,
                TOKEN_TYPE.IS_LESSER_EQUAL,
                TOKEN_TYPE.GREATER_THAN,
                TOKEN_TYPE.IS_GREATER_EQUAL,
            }:
                return self._emit_comparison(expression)
            if expression.operator in {
                TOKEN_TYPE.LEFT_BITSHIFT,
                TOKEN_TYPE.RIGHT_BITSHIFT,
            }:
                operation_type, operation_name = (
                    (expected_type, expected_name)
                    if isinstance(expected_type, ir.IntType)
                    else self._common_binary_type(expression)
                )
                if not isinstance(operation_type, ir.IntType):
                    raise CodegenError("bit shifts require integer operands")
                unsigned = bool(
                    operation_name
                    and (operation_name.startswith("u") or operation_name == "usize")
                )
                left, _ = self._emit_expression(
                    expression.left, operation_type, operation_name, unsigned
                )
                right, _ = self._emit_expression(
                    expression.right, operation_type, operation_name, unsigned
                )
                operation = (
                    self.builder.shl
                    if expression.operator == TOKEN_TYPE.LEFT_BITSHIFT
                    else (self.builder.lshr if unsigned else self.builder.ashr)
                )
                return operation(left, right), False
            operation_type = expected_type
            operation_name = expected_name
            if operation_type is None:
                left_info = self._infer_expression_type(expression.left)
                right_info = self._infer_expression_type(expression.right)
                if left_info and right_info:
                    if isinstance(
                        left_info[0], (ir.FloatType, ir.DoubleType)
                    ) and isinstance(right_info[0], (ir.FloatType, ir.DoubleType)):
                        operation_type = (
                            ir.DoubleType()
                            if isinstance(left_info[0], ir.DoubleType)
                            or isinstance(right_info[0], ir.DoubleType)
                            else ir.FloatType()
                        )
                        operation_name = (
                            "f64"
                            if isinstance(operation_type, ir.DoubleType)
                            else "f32"
                        )
                    else:
                        operation_type, operation_name = left_info
                elif left_info:
                    operation_type, operation_name = left_info
                elif right_info:
                    operation_type, operation_name = right_info
                else:
                    operation_type = (
                        ir.DoubleType()
                        if self._expression_is_float(expression)
                        else ir.IntType(64)
                    )
                    operation_name = (
                        "f64" if isinstance(operation_type, ir.DoubleType) else "i64"
                    )
            unsigned = bool(
                operation_name
                and (operation_name.startswith("u") or operation_name == "usize")
            )
            left, _ = self._emit_expression(
                expression.left, operation_type, operation_name, unsigned
            )
            right, _ = self._emit_expression(
                expression.right, operation_type, operation_name, unsigned
            )
            if left.type != right.type:
                raise CodegenError(
                    f"operator operands have different types {left.type} and {right.type}"
                )
            is_float = isinstance(left.type, (ir.FloatType, ir.DoubleType))
            if is_float:
                operation = {
                    TOKEN_TYPE.PLUS: self.builder.fadd,
                    TOKEN_TYPE.MINUS: self.builder.fsub,
                    TOKEN_TYPE.ASTERISK: self.builder.fmul,
                    TOKEN_TYPE.SLASH: self.builder.fdiv,
                    TOKEN_TYPE.PERCENT: self.builder.frem,
                }.get(expression.operator)
            else:
                operation = {
                    TOKEN_TYPE.PLUS: self.builder.add,
                    TOKEN_TYPE.MINUS: self.builder.sub,
                    TOKEN_TYPE.ASTERISK: self.builder.mul,
                    TOKEN_TYPE.SLASH: (
                        self.builder.udiv if unsigned else self.builder.sdiv
                    ),
                    TOKEN_TYPE.PERCENT: (
                        self.builder.urem if unsigned else self.builder.srem
                    ),
                }.get(expression.operator)
            if operation is None:
                raise CodegenError(
                    f"unsupported binary operator: {expression.operator}"
                )
            return operation(left, right), is_float
        if isinstance(expression, ArrayLiteral):
            raise CodegenError("array literals are only valid as array initializers")
        raise CodegenError(f"unsupported AST node: {type(expression).__name__}")

    def _emit_call(self, expression: Call, allow_void: bool = False) -> ir.Value | None:
        name = self._expression_name(expression.callee)
        symbol = self.functions.get(name)
        if expression.type_arguments:
            generic = self.generic_functions.get(name)
            if generic is None:
                raise CodegenError(f"unknown generic function: {name}")
            path, template = generic
            symbol = self._instantiate_generic_function(
                path, template, expression.type_arguments
            )
        if symbol is not None:
            function_value = symbol.function
            return_spec = symbol.return_type
            parameter_specs = symbol.parameter_types
        else:
            variable = self.variables.get(name)
            if (
                variable is None
                or not variable[3].is_function
                or variable[3].pointer_depth
            ):
                raise CodegenError(f"unknown function or function pointer: {name}")
            pointer, _, is_volatile, spec = variable
            function_value = self._load_variable(pointer, spec)
            return_spec = spec.function_return
            parameter_specs = spec.function_parameters

        if len(expression.arguments) != len(parameter_specs):
            raise CodegenError(
                f"function {name!r} expects {len(parameter_specs)} argument(s), "
                f"got {len(expression.arguments)}"
            )
        arguments = [
            self._emit_for_type(
                value,
                self._value_type(parameter),
                unsigned=parameter.name.startswith("u")
                or parameter.name in {"usize", "bool"},
                expected_name=self._type_name(parameter),
            )
            for value, parameter in zip(expression.arguments, parameter_specs)
        ]
        result = self.builder.call(function_value, arguments)
        if return_spec.name == "void" and return_spec.pointer_depth == 0:
            if not allow_void:
                raise CodegenError("a void function call cannot be used as a value")
            return None
        return result

    def _emit_number(self, number: NumberLiteral) -> tuple[ir.Value, bool]:
        if number.token_type == TOKEN_TYPE.FLOAT:
            return ir.Constant(ir.DoubleType(), float(number.value)), True
        if number.token_type in _INTEGER_TOKENS:
            value = int(number.value, _BASES[number.token_type])
            return ir.Constant(ir.IntType(64), value), False
        raise CodegenError(f"unsupported numeric token: {number.token_type}")

    def _emit_string_pointer(self, literal: TextLiteral) -> ir.Value:
        raw = self._decode_text(literal)
        global_string = self._add_string_global(raw)
        return self.builder.gep(
            global_string,
            [ir.Constant(ir.IntType(32), 0), ir.Constant(ir.IntType(32), 0)],
            inbounds=True,
        )

    def _add_string_global(self, raw: bytes) -> ir.GlobalVariable:
        array_type = ir.ArrayType(ir.IntType(8), len(raw))
        name = f".nitro.str.{self._string_index}"
        self._string_index += 1
        global_string = ir.GlobalVariable(self.module, array_type, name=name)
        global_string.linkage = "private"
        global_string.global_constant = True
        global_string.unnamed_addr = True
        global_string.initializer = ir.Constant(
            array_type, [ir.Constant(ir.IntType(8), byte) for byte in raw]
        )
        return global_string

    def _constant_string_pointer(self, value: str | bytes) -> ir.Constant:
        raw = value.encode("utf-8") if isinstance(value, str) else value
        global_string = self._add_string_global(raw)
        return global_string.gep(
            [ir.Constant(ir.IntType(32), 0), ir.Constant(ir.IntType(32), 0)],
            inbounds=True,
        )

    @staticmethod
    def _decode_text(literal: TextLiteral) -> bytes:
        quote = "'" if literal.token_type == TOKEN_TYPE.CHARACTER else '"'
        if (
            len(literal.value) < 2
            or literal.value[0] != quote
            or literal.value[-1] != quote
        ):
            raise CodegenError("expected a quoted text literal")
        contents = literal.value[1:-1]
        output = bytearray()
        chunk_start = 0
        index = 0
        while index < len(contents):
            if (
                contents[index] == "\\"
                and index + 2 < len(contents)
                and contents[index + 1] == "0"
                and contents[index + 2] in "xobiu"
            ):
                chunk = contents[chunk_start:index]
                if chunk:
                    try:
                        decoded = python_ast.literal_eval(quote + chunk + quote)
                    except (SyntaxError, ValueError) as error:
                        raise CodegenError(
                            f"invalid string escape in {literal.value}"
                        ) from error
                    output.extend(decoded.encode("utf-8"))

                marker = contents[index + 2]
                base = {"x": 16, "o": 8, "b": 2, "i": 10, "u": 10}[marker]
                digits_start = index + 3
                digits_end = digits_start
                if (
                    marker == "i"
                    and digits_end < len(contents)
                    and contents[digits_end] in "+-"
                ):
                    digits_end += 1
                valid_digits = {
                    2: "01",
                    8: "01234567",
                    10: "0123456789",
                    16: "0123456789abcdefABCDEF",
                }[base]
                digit_count = 0
                while (
                    digits_end < len(contents) and contents[digits_end] in valid_digits
                ):
                    digits_end += 1
                    digit_count += 1
                if digit_count == 0:
                    raise CodegenError(
                        f"numeric string escape {contents[index:digits_end]!r} has no digits"
                    )
                digits = contents[digits_start:digits_end]
                try:
                    value = int(digits, base)
                except ValueError as error:
                    raise CodegenError(
                        f"invalid numeric string escape {contents[index:digits_end]!r}"
                    ) from error
                minimum, maximum = (-128, 127) if marker == "i" else (0, 255)
                if not minimum <= value <= maximum:
                    kind = "signed byte" if marker == "i" else "byte"
                    raise CodegenError(
                        f"numeric string escape {contents[index:digits_end]!r} "
                        f"does not fit in a {kind} ({minimum} through {maximum})"
                    )
                output.append(value & 0xFF)
                index = digits_end
                chunk_start = index
                continue
            if contents[index] == "\\" and index + 1 < len(contents):
                index += 2
            else:
                index += 1

        chunk = contents[chunk_start:]
        if chunk:
            try:
                decoded = python_ast.literal_eval(quote + chunk + quote)
            except (SyntaxError, ValueError) as error:
                raise CodegenError(
                    f"invalid string escape in {literal.value}"
                ) from error
            output.extend(decoded.encode("utf-8"))
        return bytes(output)
