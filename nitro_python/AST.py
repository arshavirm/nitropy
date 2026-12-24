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
class AddressOf:
    operand: "Expression"


@dataclass(frozen=True)
class Cast:
    target: "TypeSpec"
    operand: "Expression"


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


Expression = (NumberLiteral | TextLiteral | BooleanLiteral | NullLiteral |
              Identifier | MemberAccess | AddressOf | Cast | ArrayLiteral |
              UnaryOperation | BinaryOperation)


@dataclass(frozen=True)
class TypeSpec:
    name: str
    pointer_depth: int = 0
    array_size: int | None = None
    is_array: bool = False
    is_const: bool = False
    is_volatile: bool = False
    alignment: int | None = None


@dataclass(frozen=True)
class VariableDeclaration:
    type_spec: TypeSpec
    name: str
    initializer: Expression | None
    exported: bool = False


@dataclass(frozen=True)
class IfStatement:
    branches: tuple[tuple[Expression, "Block"], ...]
    else_block: "Block | None" = None


@dataclass(frozen=True)
class ImportDeclaration:
    path: tuple[str, ...]


@dataclass(frozen=True)
class ModuleDeclaration:
    name: str
    statements: tuple["Statement", ...]
    exported: bool = False


Statement = VariableDeclaration | IfStatement | ImportDeclaration | ModuleDeclaration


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
        return tuple(statement for statement in self.statements
                     if isinstance(statement, VariableDeclaration))


@dataclass(frozen=True)
class Program:
    declarations: tuple[VariableDeclaration, ...]
    entries: tuple[EntryPoint, ...] = ()
    statements: tuple[Statement, ...] | None = None
