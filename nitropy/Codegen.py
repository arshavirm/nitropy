import ast as python_ast
import ctypes

import llvmlite.binding as llvm
from llvmlite import ir
from llvmlite.ir import instructions

from .AST import (
    AddressOf, ArrayLiteral, BinaryOperation, BooleanLiteral, Cast, EntryPoint,
    Expression, Identifier, NullLiteral, NumberLiteral, Program, TextLiteral, TypeSpec,
    UnaryOperation, VariableDeclaration,
)
from .Lexer import Lexer
from .Parser import Parser
from .Token import TOKEN_TYPE


_INTEGER_TOKENS = {
    TOKEN_TYPE.INTEGER, TOKEN_TYPE.BINARY, TOKEN_TYPE.OCTAL,
    TOKEN_TYPE.HEXADECIMAL,
}
_BASES = {
    TOKEN_TYPE.INTEGER: 10,
    TOKEN_TYPE.BINARY: 2,
    TOKEN_TYPE.OCTAL: 8,
    TOKEN_TYPE.HEXADECIMAL: 16,
}


class CodegenError(Exception):
    """Raised when an AST node cannot be lowered to LLVM IR."""


class _VolatileLoad(instructions.LoadInstr):
    def descr(self, buf):
        (ptr,) = self.operands
        align = f", align {self.align}" if self.align is not None else ""
        buf.append(f"load volatile {self.type}, {ptr.type} {ptr.get_reference()}{align}"
                   f"{self._stringify_metadata(leading_comma=True)}\n")


class _VolatileStore(instructions.StoreInstr):
    def __init__(self, parent, value, ptr, align=None):
        super().__init__(parent, value, ptr)
        self.align = align

    def descr(self, buf):
        value, ptr = self.operands
        align = f", align {self.align}" if self.align is not None else ""
        buf.append(f"store volatile {value.type} {value.get_reference()}, "
                   f"{ptr.type} {ptr.get_reference()}{align}"
                   f"{self._stringify_metadata(leading_comma=True)}\n")


class CodeGenerator:
    def __init__(self, module_name: str = "nitro") -> None:
        self.module = ir.Module(name=module_name)
        self.builder: ir.IRBuilder | None = None
        self.variables: dict[str, tuple[ir.Value, ir.Type, bool, TypeSpec]] = {}
        self._string_index = 0

    def generate(self, node: Expression | Program, entry_name: str | None = None) -> ir.Module:
        if isinstance(node, Program):
            return self._generate_program(node, entry_name)

        result_info = self._infer_expression_type(node)
        if result_info is not None:
            result_type = result_info[0]
        else:
            result_type = ir.DoubleType() if self._expression_is_float(node) else ir.IntType(64)
        function = ir.Function(self.module, ir.FunctionType(result_type, ()), name="nitro_expr")
        self.builder = ir.IRBuilder(function.append_basic_block(name="entry"))
        value, is_float = self._emit_expression(node)
        if isinstance(result_type, ir.DoubleType) and not is_float:
            value = self.builder.sitofp(value, ir.DoubleType())
        self.builder.ret(value)
        return self.module

    def _generate_program(self, program: Program, entry_name: str | None) -> ir.Module:
        if program.entries:
            if entry_name is None:
                raise CodegenError("an entry name is required when compiling a program with entries")
            matches = [entry for entry in program.entries if entry.name == entry_name]
            if not matches:
                available = ", ".join(entry.name for entry in program.entries)
                raise CodegenError(f"entry {entry_name!r} does not exist; available entries: {available}")
            if len(matches) != 1:
                raise CodegenError(f"entry {entry_name!r} is declared more than once")
            declarations = matches[0].declarations
            function_name = entry_name
        else:
            declarations = program.declarations
            function_name = "nitro_main"

        function = ir.Function(self.module, ir.FunctionType(ir.VoidType(), ()), name=function_name)
        self.builder = ir.IRBuilder(function.append_basic_block(name="entry"))
        for declaration in declarations:
            self._emit_declaration(declaration)
        self.builder.ret_void()
        return self.module

    def _emit_declaration(self, declaration: VariableDeclaration) -> None:
        spec = declaration.type_spec
        if declaration.name in self.variables:
            raise CodegenError(f"duplicate variable: {declaration.name}")
        if spec.name == "void" and spec.pointer_depth == 0:
            raise CodegenError("a variable cannot have type void")
        if spec.is_const and declaration.initializer is None:
            raise CodegenError(f"const variable {declaration.name!r} needs an initializer")

        if spec.is_array and spec.array_size is None:
            if isinstance(declaration.initializer, ArrayLiteral):
                spec = TypeSpec(spec.name, spec.pointer_depth,
                                len(declaration.initializer.elements), True,
                                spec.is_const, spec.is_volatile, spec.alignment)
            elif isinstance(declaration.initializer, TextLiteral) and declaration.initializer.token_type == TOKEN_TYPE.STRING:
                spec = TypeSpec(spec.name, spec.pointer_depth,
                                len(self._decode_text(declaration.initializer).encode("utf-8")), True,
                                spec.is_const, spec.is_volatile, spec.alignment)
            else:
                raise CodegenError("an unsized array needs a string or array initializer")

        value_type = self._value_type(spec)
        slot = self.builder.alloca(value_type, name=declaration.name)
        if spec.alignment is not None:
            slot.align = spec.alignment
        self.variables[declaration.name] = (slot, value_type, spec.is_volatile, spec)

        initializer = declaration.initializer
        if initializer is None:
            return
        if spec.is_array:
            if isinstance(initializer, Cast):
                value, _ = self._emit_expression(initializer)
                if value.type != value_type:
                    raise CodegenError(f"cast produced {value.type}; expected {value_type}")
                self.builder.store(value, slot, align=spec.alignment)
            else:
                self._initialize_array(slot, value_type, spec, initializer)
            return
        value = self._emit_for_type(
            initializer, value_type,
            unsigned=spec.name.startswith("u") or spec.name in {"usize", "bool"},
            expected_name=spec.name,
        )
        if spec.is_volatile:
            self.builder._insert(_VolatileStore(self.builder.block, value, slot, spec.alignment))
        else:
            self.builder.store(value, slot, align=spec.alignment)

    def _initialize_array(self, slot: ir.Value, array_type: ir.ArrayType,
                          spec: TypeSpec, initializer: Expression) -> None:
        if isinstance(initializer, TextLiteral) and initializer.token_type == TOKEN_TYPE.STRING:
            raw = self._decode_text(initializer).encode("utf-8")
            values: tuple[Expression, ...] = tuple(
                NumberLiteral(str(byte), TOKEN_TYPE.INTEGER) for byte in raw
            )
        elif isinstance(initializer, ArrayLiteral):
            values = initializer.elements
        else:
            raise CodegenError("array initializer must be a string or brace-enclosed list")
        if len(values) != array_type.count:
            raise CodegenError(
                f"array {array_type.count} elements long cannot be initialized with {len(values)} elements"
            )
        element_type = array_type.element
        for index, expression in enumerate(values):
            address = self.builder.gep(
                slot, [ir.Constant(ir.IntType(32), 0), ir.Constant(ir.IntType(32), index)],
                inbounds=True,
            )
            value = self._emit_for_type(
                expression, element_type,
                unsigned=spec.name.startswith("u") or spec.name in {"usize", "bool"},
                expected_name=spec.name,
            )
            if spec.is_volatile:
                self.builder._insert(_VolatileStore(self.builder.block, value, address))
            else:
                self.builder.store(value, address)

    def _value_type(self, spec: TypeSpec) -> ir.Type:
        base_types: dict[str, ir.Type] = {
            "i8": ir.IntType(8), "u8": ir.IntType(8),
            "i16": ir.IntType(16), "u16": ir.IntType(16),
            "i32": ir.IntType(32), "u32": ir.IntType(32),
            "i64": ir.IntType(64), "u64": ir.IntType(64),
            "i128": ir.IntType(128), "u128": ir.IntType(128),
            "isize": ir.IntType(ctypes.sizeof(ctypes.c_void_p) * 8),
            "usize": ir.IntType(ctypes.sizeof(ctypes.c_void_p) * 8),
            "f32": ir.FloatType(), "f64": ir.DoubleType(),
            "bool": ir.IntType(1), "void": ir.IntType(8),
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

    @staticmethod
    def _type_name(spec: TypeSpec) -> str:
        return f"{spec.name}{'*' * spec.pointer_depth}"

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
            return value_type.count * CodeGenerator._type_size(value_type.element)
        raise CodegenError(f"cannot determine the size of cast type {value_type}")

    def _emit_cast(self, cast: Cast) -> tuple[ir.Value, bool]:
        destination_type = self._value_type(cast.target)
        destination_name = self._type_name(cast.target)

        # Arrays are memory objects, so reinterpret their address then load the
        # destination aggregate. LLVM does not permit aggregate-to-aggregate bitcast.
        if isinstance(destination_type, ir.ArrayType):
            if not isinstance(cast.operand, Identifier):
                raise CodegenError("an array cast requires an array variable")
            try:
                slot, source_type, _, source_spec = self.variables[cast.operand.name]
            except KeyError as error:
                raise CodegenError(f"unknown variable: {cast.operand.name}") from error
            if not isinstance(source_type, ir.ArrayType):
                raise CodegenError("an array cast requires an array source")
            if self._type_size(source_type) != self._type_size(destination_type):
                raise CodegenError("reinterpret casts require source and destination to have equal byte sizes")
            destination_pointer = self.builder.bitcast(slot, destination_type.as_pointer())
            value = self.builder.load(destination_pointer)
            return value, False

        source_value, _ = self._emit_expression(cast.operand)
        source_type = source_value.type
        if isinstance(source_type, ir.ArrayType) or isinstance(destination_type, ir.ArrayType):
            raise CodegenError("array casts require array types on both sides")
        if self._type_size(source_type) != self._type_size(destination_type):
            raise CodegenError("reinterpret casts require source and destination to have equal byte sizes")
        if isinstance(source_type, ir.PointerType) != isinstance(destination_type, ir.PointerType):
            raise CodegenError("reinterpret casts cannot mix pointer and non-pointer types")
        if isinstance(source_type, ir.IntType) and isinstance(destination_type, ir.IntType):
            if source_type.width == 1 and destination_type.width > 1:
                return self.builder.zext(source_value, destination_type), False
            if destination_type.width == 1 and source_type.width > 1:
                return self.builder.trunc(source_value, destination_type), False
        try:
            value = self.builder.bitcast(source_value, destination_type)
        except (TypeError, ValueError) as error:
            raise CodegenError(f"cannot reinterpret {source_type} as {destination_type}") from error
        return value, isinstance(destination_type, (ir.FloatType, ir.DoubleType))

    def _emit_for_type(self, expression: Expression, expected: ir.Type,
                       unsigned: bool = False, expected_name: str | None = None) -> ir.Value:
        if isinstance(expected, ir.ArrayType):
            raise CodegenError("array values must be initialized with a string or list")
        if expected_name == "bool":
            is_bool_expression = isinstance(expression, (BooleanLiteral, Identifier))
            is_bool_expression |= isinstance(expression, Cast) and expression.target.name == "bool"
            is_bool_expression |= (
                isinstance(expression, UnaryOperation)
                and expression.operator == TOKEN_TYPE.LOGICAL_NOT
            )
            is_bool_expression |= (
                isinstance(expression, BinaryOperation)
                and expression.operator in {
                    TOKEN_TYPE.IS_EQUAL, TOKEN_TYPE.IS_NOT_EQUAL,
                    TOKEN_TYPE.LESSER_THAN, TOKEN_TYPE.IS_LESSER_EQUAL,
                    TOKEN_TYPE.GREATER_THAN, TOKEN_TYPE.IS_GREATER_EQUAL,
                    TOKEN_TYPE.LOGICAL_AND, TOKEN_TYPE.LOGICAL_OR,
                    TOKEN_TYPE.LOGICAL_XOR,
                }
            )
            if not is_bool_expression:
                raise CodegenError("bool variables require a bool value or a bool-producing expression")
        if isinstance(expected, ir.IntType) and isinstance(expression, NumberLiteral):
            integer = self._integer_literal_value(expression)
            if integer is not None:
                if expected_name == "bool":
                    raise CodegenError("bool variables must be initialized with true or false")
                return self._integer_constant(integer, expected, unsigned, expression.value)
            if expression.token_type == TOKEN_TYPE.FLOAT:
                raise CodegenError("a floating-point literal cannot initialize an integer type")
        if isinstance(expected, ir.IntType) and isinstance(expression, UnaryOperation):
            if expression.operator in {TOKEN_TYPE.PLUS, TOKEN_TYPE.MINUS} and isinstance(expression.operand, NumberLiteral):
                integer = self._integer_literal_value(expression.operand)
                if integer is not None:
                    if expression.operator == TOKEN_TYPE.MINUS:
                        integer = -integer
                    return self._integer_constant(integer, expected, unsigned, str(integer))
        if isinstance(expected, (ir.FloatType, ir.DoubleType)) and isinstance(expression, NumberLiteral):
            if expression.token_type == TOKEN_TYPE.FLOAT:
                return ir.Constant(expected, float(expression.value))
            integer = self._integer_literal_value(expression)
            if integer is not None:
                raise CodegenError("an integer literal cannot initialize a floating-point type")
        if isinstance(expected, (ir.FloatType, ir.DoubleType)) and isinstance(expression, TextLiteral):
            raise CodegenError("a character literal cannot initialize a floating-point type")
        if isinstance(expression, NullLiteral):
            if not isinstance(expected, ir.PointerType):
                raise CodegenError("null can only initialize a pointer")
            return ir.Constant(expected, None)
        if isinstance(expression, TextLiteral) and expression.token_type == TOKEN_TYPE.STRING:
            value = self._emit_string_pointer(expression)
            return self._coerce(value, expected, expected_name=expected_name)
        value, _ = self._emit_expression(
            expression, expected_type=expected, expected_name=expected_name,
            expected_unsigned=unsigned,
        )
        return self._coerce(value, expected, expected_name=expected_name)

    @staticmethod
    def _integer_literal_value(expression: NumberLiteral) -> int | None:
        if expression.token_type not in _INTEGER_TOKENS:
            return None
        return int(expression.value, _BASES[expression.token_type])

    @staticmethod
    def _integer_constant(value: int, expected: ir.IntType, unsigned: bool,
                          spelling: str) -> ir.Constant:
        minimum = 0 if unsigned else -(1 << (expected.width - 1))
        maximum = ((1 << expected.width) - 1 if unsigned
                   else (1 << (expected.width - 1)) - 1)
        if not minimum <= value <= maximum:
            raise CodegenError(f"integer literal {spelling} does not fit in the destination type")
        return ir.Constant(expected, value)

    def _coerce(self, value: ir.Value, expected: ir.Type,
                source_name: str | None = None,
                expected_name: str | None = None) -> ir.Value:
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
                if source_name and expected_name and not self._integer_names_compatible(source_name, expected_name):
                    raise CodegenError(f"cannot convert {source_name} to {expected_name}: signedness or width differs")
                if source_name and source_name.startswith("u"):
                    return self.builder.zext(value, expected)
                return self.builder.sext(value, expected)
            if value.type.width > expected.width:
                if source_name and expected_name and not self._integer_names_compatible(source_name, expected_name):
                    raise CodegenError(f"cannot convert {source_name} to {expected_name}: signedness or width differs")
                return self.builder.trunc(value, expected)
            return value
        if isinstance(expected, (ir.FloatType, ir.DoubleType)):
            if isinstance(value.type, ir.IntType):
                if source_name and (source_name.startswith("u") or source_name == "usize"):
                    return self.builder.uitofp(value, expected)
                return self.builder.sitofp(value, expected)
            if isinstance(value.type, (ir.FloatType, ir.DoubleType)):
                if isinstance(value.type, ir.DoubleType) and isinstance(expected, ir.FloatType):
                    return self.builder.fptrunc(value, expected)
                if isinstance(value.type, ir.FloatType) and isinstance(expected, ir.DoubleType):
                    return self.builder.fpext(value, expected)
                return value
        if isinstance(expected, ir.IntType) and isinstance(value.type, (ir.FloatType, ir.DoubleType)):
            if expected_name and (expected_name.startswith("u") or expected_name == "usize"):
                return self.builder.fptoui(value, expected)
            return self.builder.fptosi(value, expected)
        raise CodegenError(f"cannot convert {value.type} to {expected}")

    @staticmethod
    def _integer_names_compatible(source: str, destination: str) -> bool:
        def shape(name: str) -> tuple[str, int] | None:
            if name == "bool":
                return ("bool", 1)
            if name in {"isize", "usize"}:
                return ("unsigned" if name == "usize" else "signed",
                        ctypes.sizeof(ctypes.c_void_p) * 8)
            if len(name) >= 2 and name[0] in "iu" and name[1:].isdigit():
                return ("unsigned" if name[0] == "u" else "signed", int(name[1:]))
            return None
        return shape(source) == shape(destination)

    def _validate_value_type(self, source_name: str, source_type: ir.Type,
                             destination_name: str | None,
                             destination_type: ir.Type) -> None:
        if destination_name is None:
            return
        source_is_float = isinstance(source_type, (ir.FloatType, ir.DoubleType))
        destination_is_float = isinstance(destination_type, (ir.FloatType, ir.DoubleType))
        source_is_integer = isinstance(source_type, ir.IntType)
        destination_is_integer = isinstance(destination_type, ir.IntType)
        if source_is_float != destination_is_float or source_is_integer != destination_is_integer:
            raise CodegenError(f"cannot use {source_name} value where {destination_name} is required")
        if isinstance(source_type, ir.IntType) and isinstance(destination_type, ir.IntType):
            if not self._integer_names_compatible(source_name, destination_name):
                raise CodegenError(
                    f"cannot use {source_name} value where {destination_name} is required; "
                    "integer signedness and bit width must match"
                )
        elif isinstance(source_type, ir.PointerType) and isinstance(destination_type, ir.PointerType):
            if source_type != destination_type and "void" not in {source_name, destination_name}:
                raise CodegenError(f"cannot use {source_name} pointer where {destination_name} is required")

    def _expression_is_float(self, expression: Expression) -> bool:
        if isinstance(expression, NumberLiteral):
            return expression.token_type == TOKEN_TYPE.FLOAT
        if isinstance(expression, UnaryOperation):
            return self._expression_is_float(expression.operand)
        if isinstance(expression, BinaryOperation):
            return self._expression_is_float(expression.left) or self._expression_is_float(expression.right)
        return False

    def _infer_expression_type(self, expression: Expression) -> tuple[ir.Type, str | None] | None:
        if isinstance(expression, (NumberLiteral, TextLiteral)):
            if isinstance(expression, TextLiteral) and expression.token_type == TOKEN_TYPE.STRING:
                return ir.IntType(8).as_pointer(), None
            return None
        if isinstance(expression, BooleanLiteral):
            return ir.IntType(1), "bool"
        if isinstance(expression, NullLiteral):
            return ir.IntType(8).as_pointer(), None
        if isinstance(expression, Identifier):
            try:
                _, value_type, _, spec = self.variables[expression.name]
            except KeyError as error:
                raise CodegenError(f"unknown variable: {expression.name}") from error
            return value_type, self._type_name(spec)
        if isinstance(expression, AddressOf) and isinstance(expression.operand, Identifier):
            try:
                _, value_type, _, spec = self.variables[expression.operand.name]
            except KeyError as error:
                raise CodegenError(f"unknown variable: {expression.operand.name}") from error
            return value_type.as_pointer(), f"{self._type_name(spec)}*"
        if (isinstance(expression, AddressOf) and isinstance(expression.operand, UnaryOperation)
                and expression.operand.operator == TOKEN_TYPE.ASTERISK):
            return self._infer_expression_type(expression.operand.operand)
        if isinstance(expression, Cast):
            return self._value_type(expression.target), self._type_name(expression.target)
        if isinstance(expression, UnaryOperation):
            if expression.operator == TOKEN_TYPE.ASTERISK:
                pointer_info = self._infer_expression_type(expression.operand)
                if pointer_info is None or not isinstance(pointer_info[0], ir.PointerType):
                    raise CodegenError("cannot dereference a non-pointer value")
                return pointer_info[0].pointee, (pointer_info[1] or "")[:-1]
            if expression.operator == TOKEN_TYPE.LOGICAL_NOT:
                return ir.IntType(1), "bool"
            return self._infer_expression_type(expression.operand)
        if isinstance(expression, BinaryOperation):
            if expression.operator in {
                TOKEN_TYPE.IS_EQUAL, TOKEN_TYPE.IS_NOT_EQUAL,
                TOKEN_TYPE.LESSER_THAN, TOKEN_TYPE.IS_LESSER_EQUAL,
                TOKEN_TYPE.GREATER_THAN, TOKEN_TYPE.IS_GREATER_EQUAL,
                TOKEN_TYPE.LOGICAL_AND, TOKEN_TYPE.LOGICAL_OR,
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
            if isinstance(left[0], (ir.FloatType, ir.DoubleType)) and isinstance(right[0], (ir.FloatType, ir.DoubleType)):
                if isinstance(left[0], ir.DoubleType) or isinstance(right[0], ir.DoubleType):
                    return ir.DoubleType(), "f64"
                return ir.FloatType(), "f32"
            if left[0] == right[0] and (left[1] == right[1] or self._integer_names_compatible(left[1] or "", right[1] or "")):
                return left
            raise CodegenError(f"operator operands have incompatible types {left[1]} and {right[1]}")
        return None

    def _common_binary_type(self, expression: BinaryOperation) -> tuple[ir.Type, str | None]:
        left_info = self._infer_expression_type(expression.left)
        right_info = self._infer_expression_type(expression.right)
        if isinstance(expression.left, NullLiteral) and right_info and isinstance(right_info[0], ir.PointerType):
            return right_info
        if isinstance(expression.right, NullLiteral) and left_info and isinstance(left_info[0], ir.PointerType):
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
        if isinstance(left_type, ir.PointerType) and isinstance(right_type, ir.PointerType):
            if left_type != right_type:
                raise CodegenError(f"operator operands have incompatible types {left_type} and {right_type}")
            return left_type, left_name
        if isinstance(left_type, (ir.FloatType, ir.DoubleType)) and isinstance(right_type, (ir.FloatType, ir.DoubleType)):
            if isinstance(left_type, ir.DoubleType) or isinstance(right_type, ir.DoubleType):
                return ir.DoubleType(), "f64"
            return ir.FloatType(), "f32"
        if left_type == right_type and (
            left_name == right_name
            or self._integer_names_compatible(left_name or "", right_name or "")
        ):
            return left_type, left_name
        raise CodegenError(f"operator operands have incompatible types {left_name} and {right_name}")

    def _emit_logical_binary(self, expression: BinaryOperation) -> tuple[ir.Value, bool]:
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
        if (left_info and right_info and isinstance(left_info[0], ir.PointerType)
                and isinstance(right_info[0], ir.PointerType)):
            if expression.operator not in {TOKEN_TYPE.IS_EQUAL, TOKEN_TYPE.IS_NOT_EQUAL}:
                raise CodegenError("ordered comparisons are not supported for pointers")
        value_type, value_name = self._common_binary_type(expression)
        unsigned = bool(value_name and (value_name.startswith("u") or value_name == "usize"))
        left, _ = self._emit_expression(expression.left, value_type, value_name, unsigned)
        right, _ = self._emit_expression(expression.right, value_type, value_name, unsigned)
        if left.type != right.type:
            raise CodegenError(f"operator operands have different types {left.type} and {right.type}")
        predicates = {
            TOKEN_TYPE.IS_EQUAL: "==", TOKEN_TYPE.IS_NOT_EQUAL: "!=",
            TOKEN_TYPE.LESSER_THAN: "<", TOKEN_TYPE.IS_LESSER_EQUAL: "<=",
            TOKEN_TYPE.GREATER_THAN: ">", TOKEN_TYPE.IS_GREATER_EQUAL: ">=",
        }
        predicate = predicates[expression.operator]
        if isinstance(left.type, (ir.FloatType, ir.DoubleType)):
            float_predicates = {"==": "==", "!=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}
            if predicate == "!=":
                return self.builder.fcmp_unordered(float_predicates[predicate], left, right), False
            return self.builder.fcmp_ordered(float_predicates[predicate], left, right), False
        if isinstance(left.type, ir.PointerType):
            return self.builder.icmp_unsigned(predicate, left, right), False
        if not isinstance(left.type, ir.IntType):
            raise CodegenError(f"cannot compare values of type {left.type}")
        if unsigned:
            return self.builder.icmp_unsigned(predicate, left, right), False
        return self.builder.icmp_signed(predicate, left, right), False

    def _emit_expression(self, expression: Expression,
                         expected_type: ir.Type | None = None,
                         expected_name: str | None = None,
                         expected_unsigned: bool = False) -> tuple[ir.Value, bool]:
        if isinstance(expression, NumberLiteral):
            if expected_type is not None:
                return self._emit_for_type(expression, expected_type, expected_unsigned, expected_name), isinstance(expected_type, (ir.FloatType, ir.DoubleType))
            return self._emit_number(expression)
        if isinstance(expression, BooleanLiteral):
            value = ir.Constant(ir.IntType(1), int(expression.value))
            if (expected_type is not None and
                    (not isinstance(expected_type, ir.IntType) or expected_type.width != 1)):
                raise CodegenError("boolean values can only initialize bool values")
            return (self._coerce(value, expected_type, expected_name=expected_name), False) if expected_type else (value, False)
        if isinstance(expression, TextLiteral):
            if expression.token_type == TOKEN_TYPE.CHARACTER:
                if isinstance(expected_type, (ir.FloatType, ir.DoubleType)):
                    raise CodegenError("a character literal cannot initialize a floating-point type")
                raw = self._decode_text(expression).encode("utf-8")
                if len(raw) != 1:
                    raise CodegenError("a character literal must encode to exactly one byte")
                value = ir.Constant(ir.IntType(8), raw[0])
                return (self._coerce(value, expected_type, expected_name=expected_name), False) if expected_type else (value, False)
            value = self._emit_string_pointer(expression)
            return (self._coerce(value, expected_type, expected_name=expected_name), False) if expected_type else (value, False)
        if isinstance(expression, NullLiteral):
            if expected_type is not None and not isinstance(expected_type, ir.PointerType):
                raise CodegenError("null can only initialize a pointer")
            value = ir.Constant(expected_type, None) if isinstance(expected_type, ir.PointerType) else ir.Constant(ir.IntType(8).as_pointer(), None)
            return (value, False)
        if isinstance(expression, Cast):
            value, is_float = self._emit_cast(expression)
            if expected_type is not None and value.type != expected_type:
                raise CodegenError(f"cast type {value.type} does not match expected type {expected_type}")
            return value, is_float
        if isinstance(expression, Identifier):
            try:
                slot, value_type, is_volatile, spec = self.variables[expression.name]
            except KeyError as error:
                raise CodegenError(f"unknown variable: {expression.name}") from error
            if isinstance(value_type, ir.ArrayType):
                raise CodegenError("array values can only be used in array casts or initializers")
            if expected_type is not None:
                self._validate_value_type(self._type_name(spec), value_type, expected_name, expected_type)
            if is_volatile:
                value = _VolatileLoad(self.builder.block, slot)
                self.builder._insert(value)
            else:
                value = self.builder.load(slot)
            if expected_type is not None:
                value = self._coerce(value, expected_type, self._type_name(spec), expected_name)
            return value, isinstance(value_type, (ir.FloatType, ir.DoubleType))
        if isinstance(expression, AddressOf):
            if (isinstance(expression.operand, UnaryOperation)
                    and expression.operand.operator == TOKEN_TYPE.ASTERISK):
                pointer, _ = self._emit_expression(expression.operand.operand)
                return (self._coerce(pointer, expected_type, expected_name=expected_name), False) if expected_type else (pointer, False)
            if not isinstance(expression.operand, Identifier):
                raise CodegenError("address-of requires a variable or dereferenced pointer")
            try:
                slot, _, _, _ = self.variables[expression.operand.name]
            except KeyError as error:
                raise CodegenError(f"unknown variable: {expression.operand.name}") from error
            return (self._coerce(slot, expected_type, expected_name=expected_name), False) if expected_type else (slot, False)
        if isinstance(expression, UnaryOperation):
            if expression.operator == TOKEN_TYPE.ASTERISK:
                pointer, _ = self._emit_expression(expression.operand)
                if not isinstance(pointer.type, ir.PointerType):
                    raise CodegenError("cannot dereference a non-pointer value")
                value = self.builder.load(pointer)
                if expected_type is not None:
                    value = self._coerce(value, expected_type, expected_name=expected_name)
                return value, isinstance(value.type, (ir.FloatType, ir.DoubleType))
            if expression.operator == TOKEN_TYPE.LOGICAL_NOT:
                value, _ = self._emit_expression(expression.operand, ir.IntType(1), "bool")
                return self.builder.not_(value), False
            if isinstance(expected_type, ir.IntType) and isinstance(expression.operand, NumberLiteral):
                integer = self._integer_literal_value(expression.operand)
                if integer is not None:
                    if expression.operator == TOKEN_TYPE.MINUS:
                        integer = -integer
                    return self._integer_constant(integer, expected_type, expected_unsigned, str(integer)), False
            value, is_float = self._emit_expression(expression.operand, expected_type, expected_name, expected_unsigned)
            if expression.operator == TOKEN_TYPE.PLUS:
                return value, is_float
            if expression.operator == TOKEN_TYPE.MINUS:
                if is_float:
                    return self.builder.fsub(ir.Constant(value.type, 0.0), value), True
                return self.builder.sub(ir.Constant(value.type, 0), value), False
            raise CodegenError(f"unsupported unary operator: {expression.operator}")
        if isinstance(expression, BinaryOperation):
            if expression.operator in {
                TOKEN_TYPE.LOGICAL_AND, TOKEN_TYPE.LOGICAL_OR, TOKEN_TYPE.LOGICAL_XOR,
            }:
                return self._emit_logical_binary(expression)
            if expression.operator in {
                TOKEN_TYPE.IS_EQUAL, TOKEN_TYPE.IS_NOT_EQUAL,
                TOKEN_TYPE.LESSER_THAN, TOKEN_TYPE.IS_LESSER_EQUAL,
                TOKEN_TYPE.GREATER_THAN, TOKEN_TYPE.IS_GREATER_EQUAL,
            }:
                return self._emit_comparison(expression)
            if expression.operator in {TOKEN_TYPE.LEFT_BITSHIFT, TOKEN_TYPE.RIGHT_BITSHIFT}:
                operation_type, operation_name = (
                    (expected_type, expected_name)
                    if isinstance(expected_type, ir.IntType)
                    else self._common_binary_type(expression)
                )
                if not isinstance(operation_type, ir.IntType):
                    raise CodegenError("bit shifts require integer operands")
                unsigned = bool(operation_name and (operation_name.startswith("u") or operation_name == "usize"))
                left, _ = self._emit_expression(expression.left, operation_type, operation_name, unsigned)
                right, _ = self._emit_expression(expression.right, operation_type, operation_name, unsigned)
                operation = self.builder.shl if expression.operator == TOKEN_TYPE.LEFT_BITSHIFT else (
                    self.builder.lshr if unsigned else self.builder.ashr
                )
                return operation(left, right), False
            operation_type = expected_type
            operation_name = expected_name
            if operation_type is None:
                left_info = self._infer_expression_type(expression.left)
                right_info = self._infer_expression_type(expression.right)
                if left_info and right_info:
                    if isinstance(left_info[0], (ir.FloatType, ir.DoubleType)) and isinstance(right_info[0], (ir.FloatType, ir.DoubleType)):
                        operation_type = ir.DoubleType() if isinstance(left_info[0], ir.DoubleType) or isinstance(right_info[0], ir.DoubleType) else ir.FloatType()
                        operation_name = "f64" if isinstance(operation_type, ir.DoubleType) else "f32"
                    else:
                        operation_type, operation_name = left_info
                elif left_info:
                    operation_type, operation_name = left_info
                elif right_info:
                    operation_type, operation_name = right_info
                else:
                    operation_type = ir.DoubleType() if self._expression_is_float(expression) else ir.IntType(64)
                    operation_name = "f64" if isinstance(operation_type, ir.DoubleType) else "i64"
            unsigned = bool(operation_name and (operation_name.startswith("u") or operation_name == "usize"))
            left, _ = self._emit_expression(expression.left, operation_type, operation_name, unsigned)
            right, _ = self._emit_expression(expression.right, operation_type, operation_name, unsigned)
            if left.type != right.type:
                raise CodegenError(f"operator operands have different types {left.type} and {right.type}")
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
                    TOKEN_TYPE.SLASH: self.builder.udiv if unsigned else self.builder.sdiv,
                    TOKEN_TYPE.PERCENT: self.builder.urem if unsigned else self.builder.srem,
                }.get(expression.operator)
            if operation is None:
                raise CodegenError(f"unsupported binary operator: {expression.operator}")
            return operation(left, right), is_float
        if isinstance(expression, ArrayLiteral):
            raise CodegenError("array literals are only valid as array initializers")
        raise CodegenError(f"unsupported AST node: {type(expression).__name__}")

    def _emit_number(self, number: NumberLiteral) -> tuple[ir.Value, bool]:
        if number.token_type == TOKEN_TYPE.FLOAT:
            return ir.Constant(ir.DoubleType(), float(number.value)), True
        if number.token_type in _INTEGER_TOKENS:
            value = int(number.value, _BASES[number.token_type])
            return ir.Constant(ir.IntType(64), value), False
        raise CodegenError(f"unsupported numeric token: {number.token_type}")

    def _emit_string_pointer(self, literal: TextLiteral) -> ir.Value:
        raw = self._decode_text(literal).encode("utf-8")
        array_type = ir.ArrayType(ir.IntType(8), len(raw))
        name = f".nitro.str.{self._string_index}"
        self._string_index += 1
        global_string = ir.GlobalVariable(self.module, array_type, name=name)
        global_string.linkage = "private"
        global_string.global_constant = True
        global_string.unnamed_addr = True
        global_string.initializer = ir.Constant(array_type, [ir.Constant(ir.IntType(8), byte) for byte in raw])
        return self.builder.gep(
            global_string, [ir.Constant(ir.IntType(32), 0), ir.Constant(ir.IntType(32), 0)],
            inbounds=True,
        )

    @staticmethod
    def _decode_text(literal: TextLiteral) -> str:
        try:
            value = python_ast.literal_eval(literal.value)
        except (SyntaxError, ValueError) as error:
            raise CodegenError(f"invalid quoted literal: {literal.value}") from error
        if not isinstance(value, str):
            raise CodegenError("expected a quoted text literal")
        return value

def generate_module(node: Expression | Program, module_name: str = "nitro",
                    entry_name: str | None = None) -> ir.Module:
    return CodeGenerator(module_name).generate(node, entry_name)


def compile_source(source: str, module_name: str = "nitro",
                  entry_name: str | None = None) -> ir.Module:
    tokens = Lexer(source).tokenize()
    node = Parser(tokens).parse()
    return generate_module(node, module_name, entry_name)


def verify_module(module: ir.Module) -> llvm.ModuleRef:
    parsed_module = llvm.parse_assembly(str(module))
    parsed_module.verify()
    return parsed_module


def compile_module(module: ir.Module) -> bytes:
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    target = llvm.Target.from_default_triple()
    target_machine = target.create_target_machine()
    parsed_module = llvm.parse_assembly(str(module))
    parsed_module.triple = llvm.get_default_triple()
    parsed_module.data_layout = str(target_machine.target_data)
    parsed_module.verify()
    return target_machine.emit_object(parsed_module)
