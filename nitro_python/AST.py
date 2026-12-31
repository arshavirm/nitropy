from dataclasses import dataclass

from .Token import TOKEN_TYPE


@dataclass(frozen=True)
class NumberLiteral:
    """A numeric literal, retaining its original spelling and token kind."""

    value: str
    token_type: TOKEN_TYPE


@dataclass(frozen=True)
class TextLiteral:
    """A quoted character or string literal, retaining its source spelling."""

    value: str
    token_type: TOKEN_TYPE


@dataclass(frozen=True)
class BooleanLiteral:
    value: bool


@dataclass(frozen=True)
class NullLiteral:
    pass


@dataclass(frozen=True)
class Identifier:
    name: str


@dataclass(frozen=True)
class MemberAccess:
    value: "Expression"
    member: str


@dataclass(frozen=True)
class IndexAccess:
    value: "Expression"
    index: "Expression"


@dataclass(frozen=True)
class StructLiteral:
    type_name: str | None
    values: tuple["Expression", ...]
    type_arguments: tuple["TypeSpec", ...] = ()


@dataclass(frozen=True)
class AddressOf:
    operand: "Expression"


@dataclass(frozen=True)
class Cast:
    target: "TypeSpec"
    operand: "Expression"


@dataclass(frozen=True)
class Call:
    callee: "Expression"
    arguments: tuple["Expression", ...]
    type_arguments: tuple["TypeSpec", ...] = ()


@dataclass(frozen=True)
class MetaValue:
    name: str
    type_argument: "TypeSpec | None" = None
    value_argument: "Expression | None" = None


@dataclass(frozen=True)
class ArrayLiteral:
    elements: tuple["Expression", ...]


@dataclass(frozen=True)
class UnaryOperation:
    operator: TOKEN_TYPE
    operand: "Expression"


@dataclass(frozen=True)
class BinaryOperation:
    left: "Expression"
    operator: TOKEN_TYPE
    right: "Expression"


Expression = (
    NumberLiteral
    | TextLiteral
    | BooleanLiteral
    | NullLiteral
    | Identifier
    | MemberAccess
    | IndexAccess
    | StructLiteral
    | AddressOf
    | Cast
    | ArrayLiteral
    | UnaryOperation
    | BinaryOperation
    | Call
    | MetaValue
)


@dataclass(frozen=True)
class TypeSpec:
    name: str
    pointer_depth: int = 0
    array_size: int | None = None
    is_array: bool = False
    is_const: bool = False
    is_volatile: bool = False
    alignment: int | None = None
    function_return: "TypeSpec | None" = None
    function_parameters: tuple["TypeSpec", ...] = ()
    aggregate_definition: (
        "StructDeclaration | UnionDeclaration | EnumDeclaration | None"
    ) = None
    is_once: bool = False
    generic_arguments: tuple["TypeSpec", ...] = ()

    @property
    def is_function(self) -> bool:
        return self.function_return is not None


@dataclass(frozen=True)
class VariableDeclaration:
    type_spec: TypeSpec
    name: str
    initializer: Expression | None
    exported: bool = False


@dataclass(frozen=True)
class StructDeclaration:
    name: str | None
    fields: tuple[VariableDeclaration, ...]
    nested_types: tuple[
        "StructDeclaration | UnionDeclaration | EnumDeclaration", ...
    ] = ()
    exported: bool = False
    generic_parameters: tuple[str, ...] = ()


@dataclass(frozen=True)
class UnionDeclaration:
    name: str | None
    fields: tuple[VariableDeclaration, ...]
    nested_types: tuple[
        "StructDeclaration | UnionDeclaration | EnumDeclaration", ...
    ] = ()
    exported: bool = False
    generic_parameters: tuple[str, ...] = ()


@dataclass(frozen=True)
class EnumMember:
    name: str
    value: Expression


@dataclass(frozen=True)
class EnumDeclaration:
    name: str | None
    value_type: TypeSpec
    members: tuple[EnumMember, ...]
    exported: bool = False


@dataclass(frozen=True)
class ExposeDeclaration:
    external_name: str
    local_name: str
    type_arguments: tuple[TypeSpec, ...] = ()


@dataclass(frozen=True)
class ForeignDeclaration:
    name: str
    type_spec: TypeSpec
    exported: bool = False


@dataclass(frozen=True)
class FunctionDeclaration:
    return_type: TypeSpec
    name: str
    parameters: tuple[VariableDeclaration, ...]
    body: "Block"
    exported: bool = False
    inlined: bool = False
    generic_parameters: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReturnStatement:
    value: Expression | None = None


@dataclass(frozen=True)
class ExpressionStatement:
    expression: Expression


@dataclass(frozen=True)
class Assignment:
    target: str | Expression
    operator: TOKEN_TYPE
    value: Expression


@dataclass(frozen=True)
class IfStatement:
    branches: tuple[tuple[Expression, "Block"], ...]
    else_block: "Block | None" = None


@dataclass(frozen=True)
class MatchStatement:
    value: Expression
    cases: tuple[tuple[Expression, "Block"], ...]
    else_if_branches: tuple[tuple[Expression, "Block"], ...] = ()
    else_block: "Block | None" = None


@dataclass(frozen=True)
class WhileStatement:
    condition: Expression
    body: "Block"


@dataclass(frozen=True)
class ForStatement:
    initializer: VariableDeclaration
    condition: Expression
    increment: Assignment
    body: "Statement"


@dataclass(frozen=True)
class LoopStatement:
    body: "Block"


@dataclass(frozen=True)
class BreakStatement:
    pass


@dataclass(frozen=True)
class ContinueStatement:
    pass


@dataclass(frozen=True)
class RawEntry:
    template: TextLiteral
    constraint: TextLiteral
    value: "Expression | None" = None


@dataclass(frozen=True)
class RawStatement:
    entries: tuple[RawEntry, ...]


@dataclass(frozen=True)
class DefineMacro:
    condition: Expression
    body: "Block"


@dataclass(frozen=True)
class MessageMacro:
    kind: str
    message: TextLiteral


@dataclass(frozen=True)
class OperatorDirective:
    operator: TOKEN_TYPE
    left_type: TypeSpec
    left_name: str
    right_type: TypeSpec
    right_name: str
    return_type: TypeSpec
    return_name: str
    body: "Block"


@dataclass(frozen=True)
class BlockStatement:
    block: "Block"


@dataclass(frozen=True)
class ImportDeclaration:
    path: tuple[str, ...]


@dataclass(frozen=True)
class ModuleDeclaration:
    name: str
    statements: tuple["Statement", ...]
    exported: bool = False


Statement = (
    VariableDeclaration
    | IfStatement
    | MatchStatement
    | WhileStatement
    | ForStatement
    | LoopStatement
    | BreakStatement
    | ContinueStatement
    | RawStatement
    | DefineMacro
    | MessageMacro
    | OperatorDirective
    | BlockStatement
    | ImportDeclaration
    | ModuleDeclaration
    | StructDeclaration
    | UnionDeclaration
    | EnumDeclaration
    | ExposeDeclaration
    | ForeignDeclaration
    | FunctionDeclaration
    | ReturnStatement
    | ExpressionStatement
    | Assignment
)


@dataclass(frozen=True)
class Block:
    statements: tuple[Statement, ...]


@dataclass(frozen=True)
class EntryPoint:
    name: str
    statements: tuple[Statement, ...]

    @property
    def declarations(self) -> tuple[VariableDeclaration, ...]:
        """Top-level declarations, retained for compatibility with older AST users."""
        return tuple(
            statement
            for statement in self.statements
            if isinstance(statement, VariableDeclaration)
        )


@dataclass(frozen=True)
class Program:
    declarations: tuple[VariableDeclaration, ...]
    entries: tuple[EntryPoint, ...] = ()
    statements: tuple[Statement, ...] | None = None
    source_path: str | None = None
    source_text: str | None = None
    source_positions: dict[int, int] | None = None
