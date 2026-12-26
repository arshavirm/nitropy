from .AST import (
    AddressOf,
    ArrayLiteral,
    Assignment,
    BinaryOperation,
    BooleanLiteral,
    Call,
    Cast,
    Expression,
    ExpressionStatement,
    BlockStatement,
    BreakStatement,
    ContinueStatement,
    EntryPoint,
    Identifier,
    ExposeDeclaration,
    ForeignDeclaration,
    ForStatement,
    FunctionDeclaration,
    LoopStatement,
    NullLiteral,
    NumberLiteral,
    Program,
    ReturnStatement,
    EnumDeclaration,
    EnumMember,
    StructDeclaration,
    StructLiteral,
    TextLiteral,
    TypeSpec,
    Block,
    IfStatement,
    ImportDeclaration,
    MemberAccess,
    ModuleDeclaration,
    UnaryOperation,
    VariableDeclaration,
    WhileStatement,
    UnionDeclaration,
)
from .Token import TOKEN_TYPE, Token

_NUMBER_TOKENS = {
    TOKEN_TYPE.INTEGER,
    TOKEN_TYPE.FLOAT,
    TOKEN_TYPE.BINARY,
    TOKEN_TYPE.OCTAL,
    TOKEN_TYPE.HEXADECIMAL,
}
_TYPE_NAMES = {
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
}
_LOGICAL_OR_OPERATORS = {TOKEN_TYPE.LOGICAL_OR}
_LOGICAL_XOR_OPERATORS = {TOKEN_TYPE.LOGICAL_XOR}
_LOGICAL_AND_OPERATORS = {TOKEN_TYPE.LOGICAL_AND}
_EQUALITY_OPERATORS = {TOKEN_TYPE.IS_EQUAL, TOKEN_TYPE.IS_NOT_EQUAL}
_RELATIONAL_OPERATORS = {
    TOKEN_TYPE.LESSER_THAN,
    TOKEN_TYPE.IS_LESSER_EQUAL,
    TOKEN_TYPE.GREATER_THAN,
    TOKEN_TYPE.IS_GREATER_EQUAL,
}
_SHIFT_OPERATORS = {TOKEN_TYPE.LEFT_BITSHIFT, TOKEN_TYPE.RIGHT_BITSHIFT}
_ADDITIVE_OPERATORS = {TOKEN_TYPE.PLUS, TOKEN_TYPE.MINUS}
_MULTIPLICATIVE_OPERATORS = {
    TOKEN_TYPE.ASTERISK,
    TOKEN_TYPE.SLASH,
    TOKEN_TYPE.PERCENT,
}
_ASSIGNMENT_OPERATORS = {
    TOKEN_TYPE.EQUAL,
    TOKEN_TYPE.PLUS_EQUAL,
    TOKEN_TYPE.MINUS_EQUAL,
    TOKEN_TYPE.ASTERISK_EQUAL,
    TOKEN_TYPE.SLASH_EQUAL,
}


class ParseError(Exception):
    def __init__(self, message: str, token: Token) -> None:
        self.message = message
        self.token = token
        super().__init__(f"{message} at index {token.pos}")


class Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.index = 0
        self.known_type_names = set(_TYPE_NAMES)
        self._anonymous_type_index = 0

    @property
    def current(self) -> Token:
        if self.index >= len(self.tokens):
            if self.tokens:
                return Token(TOKEN_TYPE.EOF, None, self.tokens[-1].pos + 1)
            return Token(TOKEN_TYPE.EOF, None, 0)
        return self.tokens[self.index]

    def advance(self) -> Token:
        token = self.current
        if token.type != TOKEN_TYPE.EOF:
            self.index += 1
        return token

    def expect(self, token_type: TOKEN_TYPE, description: str) -> Token:
        if self.current.type != token_type:
            raise ParseError(f"expected {description}", self.current)
        return self.advance()

    def parse(self) -> Expression | Program:
        if self._starts_program():
            declarations = []
            entries = []
            statements = []
            while self.current.type != TOKEN_TYPE.EOF:
                if self.current.type == TOKEN_TYPE.ENTRY:
                    entries.append(self.parse_entry())
                else:
                    statement = self.parse_statement()
                    statements.append(statement)
                    if isinstance(statement, VariableDeclaration):
                        declarations.append(statement)
            return Program(tuple(declarations), tuple(entries), tuple(statements))

        expression = self.parse_expression()
        if self.current.type != TOKEN_TYPE.EOF:
            raise ParseError(f"unexpected token {self.current.value!r}", self.current)
        return expression

    def _starts_declaration(self) -> bool:
        return (
            self.current.type == TOKEN_TYPE.CONST
            or self.current.type == TOKEN_TYPE.VOID
            or (
                self.current.type == TOKEN_TYPE.FUNC
                and not self._looks_like_function_declaration()
            )
            or (
                self.current.type == TOKEN_TYPE.INTEGER
                and self.current.value in {"8", "16", "32", "64", "128"}
                and self.index + 1 < len(self.tokens)
                and self.tokens[self.index + 1].type == TOKEN_TYPE.ID
            )
            or (
                self.current.type == TOKEN_TYPE.ID
                and self.current.value in self.known_type_names
            )
        )

    def _looks_like_function_declaration(self) -> bool:
        if self.current.type != TOKEN_TYPE.FUNC:
            return False
        index = self.index + 1
        if index >= len(self.tokens):
            return False
        return_type = self.tokens[index]
        if return_type.type != TOKEN_TYPE.VOID and not (
            return_type.type == TOKEN_TYPE.ID
            and return_type.value in self.known_type_names
        ):
            return False
        index += 1
        while (
            index < len(self.tokens) and self.tokens[index].type == TOKEN_TYPE.ASTERISK
        ):
            index += 1
        return (
            index + 1 < len(self.tokens)
            and self.tokens[index].type == TOKEN_TYPE.ID
            and self.tokens[index + 1].type == TOKEN_TYPE.LPAREN
        )

    def _starts_program(self) -> bool:
        return self._starts_declaration() or self.current.type in {
            TOKEN_TYPE.ENTRY,
            TOKEN_TYPE.IF,
            TOKEN_TYPE.WHILE,
            TOKEN_TYPE.LOOP,
            TOKEN_TYPE.FOR,
            TOKEN_TYPE.BREAK,
            TOKEN_TYPE.CONTINUE,
            TOKEN_TYPE.LBRACE,
            TOKEN_TYPE.IMPORT,
            TOKEN_TYPE.MODULE,
            TOKEN_TYPE.EXPORT,
            TOKEN_TYPE.EXPOSE,
            TOKEN_TYPE.FOREIGN,
            TOKEN_TYPE.FUNC,
            TOKEN_TYPE.RETURN,
            TOKEN_TYPE.STRUCT,
            TOKEN_TYPE.UNION,
            TOKEN_TYPE.ENUM,
        }

    def _starts_anonymous_type_declaration(self) -> bool:
        if self.current.type in {TOKEN_TYPE.STRUCT, TOKEN_TYPE.UNION}:
            return (
                self.index + 1 < len(self.tokens)
                and self.tokens[self.index + 1].type == TOKEN_TYPE.LBRACE
            )
        if self.current.type == TOKEN_TYPE.ENUM and self.index + 2 < len(self.tokens):
            underlying = self.tokens[self.index + 1]
            return (
                underlying.type == TOKEN_TYPE.ID
                and underlying.value in self.known_type_names
                and self.tokens[self.index + 2].type == TOKEN_TYPE.LBRACE
            )
        return False

    def parse_entry(self) -> EntryPoint:
        self.expect(TOKEN_TYPE.ENTRY, "'entry'")
        name = self.expect(TOKEN_TYPE.ID, "an entry name")
        self.expect(TOKEN_TYPE.LBRACE, "'{'")
        statements = self.parse_block_contents()
        self.expect(TOKEN_TYPE.RBRACE, "'}'")
        return EntryPoint(name.value or "", tuple(statements))

    def parse_block_contents(self):
        statements = []
        while self.current.type not in {TOKEN_TYPE.RBRACE, TOKEN_TYPE.EOF}:
            statements.append(self.parse_statement())
        return statements

    def parse_block(self) -> Block:
        self.expect(TOKEN_TYPE.LBRACE, "'{'")
        statements = self.parse_block_contents()
        self.expect(TOKEN_TYPE.RBRACE, "'}'")
        return Block(tuple(statements))

    def parse_statement(self):
        if self.current.type == TOKEN_TYPE.LBRACE:
            return BlockStatement(self.parse_block())
        if self.current.type == TOKEN_TYPE.EXPORT:
            self.advance()
            if self.current.type == TOKEN_TYPE.MODULE:
                return self.parse_module(exported=True)
            if self._starts_declaration():
                return self.parse_declaration(exported=True)
            if self.current.type == TOKEN_TYPE.FUNC:
                return self.parse_function(exported=True)
            if self._starts_anonymous_type_declaration():
                return self.parse_declaration(exported=True)
            if self.current.type in {
                TOKEN_TYPE.STRUCT,
                TOKEN_TYPE.UNION,
                TOKEN_TYPE.ENUM,
            }:
                return self.parse_type_declaration(exported=True)
            raise ParseError(
                "expected a declaration or module after 'export'", self.current
            )
        if self.current.type == TOKEN_TYPE.EXPOSE:
            self.advance()
            external_name = self.expect(TOKEN_TYPE.ID, "an external symbol name")
            local_name = self.expect(TOKEN_TYPE.ID, "a Nitro symbol name")
            self.expect(TOKEN_TYPE.SEMICOLON, "';'")
            return ExposeDeclaration(external_name.value or "", local_name.value or "")
        if self.current.type == TOKEN_TYPE.FOREIGN:
            self.advance()
            name = self.expect(TOKEN_TYPE.ID, "a foreign symbol name")
            type_spec = self.parse_type_spec(
                allow_qualifiers=True, allow_alignment=True
            )
            self.expect(TOKEN_TYPE.SEMICOLON, "';'")
            return ForeignDeclaration(name.value or "", type_spec)
        if (
            self.current.type == TOKEN_TYPE.FUNC
            and self._looks_like_function_declaration()
        ):
            return self.parse_function()
        if self.current.type == TOKEN_TYPE.RETURN:
            self.advance()
            value = (
                None
                if self.current.type in {TOKEN_TYPE.SEMICOLON, TOKEN_TYPE.RBRACE}
                else self.parse_expression()
            )
            if self.current.type == TOKEN_TYPE.SEMICOLON:
                self.advance()
            return ReturnStatement(value)
        if self.current.type == TOKEN_TYPE.IMPORT:
            return self.parse_import()
        if self.current.type == TOKEN_TYPE.MODULE:
            return self.parse_module()
        if self._starts_anonymous_type_declaration():
            return self.parse_declaration()
        if self.current.type in {TOKEN_TYPE.STRUCT, TOKEN_TYPE.UNION, TOKEN_TYPE.ENUM}:
            return self.parse_type_declaration()
        if self.current.type == TOKEN_TYPE.IF:
            return self.parse_if_statement()
        if self.current.type == TOKEN_TYPE.WHILE:
            self.advance()
            condition = self.parse_expression()
            return WhileStatement(condition, self.parse_block())
        if self.current.type == TOKEN_TYPE.FOR:
            return self.parse_for_statement()
        if self.current.type == TOKEN_TYPE.LOOP:
            self.advance()
            return LoopStatement(self.parse_block())
        if self.current.type == TOKEN_TYPE.BREAK:
            self.advance()
            self.expect(TOKEN_TYPE.SEMICOLON, "';'")
            return BreakStatement()
        if self.current.type == TOKEN_TYPE.CONTINUE:
            self.advance()
            self.expect(TOKEN_TYPE.SEMICOLON, "';'")
            return ContinueStatement()
        if self._starts_declaration():
            return self.parse_declaration()
        if self.current.type in {
            TOKEN_TYPE.ID,
            TOKEN_TYPE.ASTERISK,
            TOKEN_TYPE.LPAREN,
        }:
            expression = self.parse_expression()
            if self.current.type in _ASSIGNMENT_OPERATORS:
                if not self._is_assignment_target(expression):
                    raise ParseError(
                        "expected a variable, field, or dereferenced pointer as assignment target",
                        self.current,
                    )
                operator = self.advance().type
                assignment = Assignment(expression, operator, self.parse_expression())
                self.expect(TOKEN_TYPE.SEMICOLON, "';'")
                return assignment
            self.expect(TOKEN_TYPE.SEMICOLON, "';'")
            return ExpressionStatement(expression)
        raise ParseError(
            "expected a declaration, import, module, or control-flow statement",
            self.current,
        )

    def parse_for_statement(self) -> ForStatement:
        self.expect(TOKEN_TYPE.FOR, "'for'")
        if not self._starts_declaration():
            raise ParseError(
                "expected a variable declaration after 'for'", self.current
            )
        initializer = self.parse_declaration()
        condition = self.parse_expression()
        self.expect(TOKEN_TYPE.SEMICOLON, "';'")
        target = self.expect(TOKEN_TYPE.ID, "an increment target")
        if self.current.type not in _ASSIGNMENT_OPERATORS:
            raise ParseError(
                "expected an assignment in the for-loop increment", self.current
            )
        operator = self.advance().type
        increment = Assignment(target.value or "", operator, self.parse_expression())
        self.expect(TOKEN_TYPE.SEMICOLON, "';'")
        return ForStatement(initializer, condition, increment, self.parse_statement())

    @staticmethod
    def _is_assignment_target(expression: Expression) -> bool:
        return isinstance(expression, (Identifier, MemberAccess)) or (
            isinstance(expression, UnaryOperation)
            and expression.operator == TOKEN_TYPE.ASTERISK
        )

    def parse_import(self) -> ImportDeclaration:
        self.expect(TOKEN_TYPE.IMPORT, "'import'")
        path = [self.expect(TOKEN_TYPE.ID, "a module or member name").value or ""]
        while self.current.type == TOKEN_TYPE.PERIOD:
            self.advance()
            path.append(self.expect(TOKEN_TYPE.ID, "a member name").value or "")
        self.expect(TOKEN_TYPE.SEMICOLON, "';'")
        return ImportDeclaration(tuple(path))

    def parse_module(self, exported: bool = False) -> ModuleDeclaration:
        self.expect(TOKEN_TYPE.MODULE, "'module'")
        name = self.expect(TOKEN_TYPE.ID, "a module name")
        self.expect(TOKEN_TYPE.LBRACE, "'{'")
        statements = self.parse_block_contents()
        self.expect(TOKEN_TYPE.RBRACE, "'}'")
        return ModuleDeclaration(name.value or "", tuple(statements), exported)

    def _anonymous_type_name(self) -> str:
        self._anonymous_type_index += 1
        return f"__anonymous_type_{self._anonymous_type_index}"

    def parse_type_declaration(self, exported: bool = False):
        if self.current.type == TOKEN_TYPE.STRUCT:
            return self.parse_struct_declaration(exported)
        if self.current.type == TOKEN_TYPE.UNION:
            return self.parse_union_declaration(exported)
        return self.parse_enum_declaration(exported)

    def parse_struct_declaration(self, exported: bool = False) -> StructDeclaration:
        self.expect(TOKEN_TYPE.STRUCT, "'struct'")
        name = None
        if self.current.type == TOKEN_TYPE.ID:
            name = self.advance().value or ""
            if name in self.known_type_names:
                raise ParseError(f"duplicate type name {name!r}", self.current)
            self.known_type_names.add(name)
        self.expect(TOKEN_TYPE.LBRACE, "'{'")
        fields: list[VariableDeclaration] = []
        nested: list[StructDeclaration | UnionDeclaration | EnumDeclaration] = []
        while self.current.type not in {TOKEN_TYPE.RBRACE, TOKEN_TYPE.EOF}:
            if self.current.type in {
                TOKEN_TYPE.STRUCT,
                TOKEN_TYPE.UNION,
                TOKEN_TYPE.ENUM,
            }:
                nested.append(self.parse_type_declaration())
            else:
                fields.append(self.parse_declaration())
        self.expect(TOKEN_TYPE.RBRACE, "'}'")
        if self.current.type == TOKEN_TYPE.SEMICOLON:
            self.advance()
        return StructDeclaration(name, tuple(fields), tuple(nested), exported)

    def parse_union_declaration(self, exported: bool = False) -> UnionDeclaration:
        self.expect(TOKEN_TYPE.UNION, "'union'")
        name = None
        if self.current.type == TOKEN_TYPE.ID:
            name = self.advance().value or ""
            if name in self.known_type_names:
                raise ParseError(f"duplicate type name {name!r}", self.current)
            self.known_type_names.add(name)
        self.expect(TOKEN_TYPE.LBRACE, "'{'")
        fields: list[VariableDeclaration] = []
        nested: list[StructDeclaration | UnionDeclaration | EnumDeclaration] = []
        while self.current.type not in {TOKEN_TYPE.RBRACE, TOKEN_TYPE.EOF}:
            if self.current.type in {
                TOKEN_TYPE.STRUCT,
                TOKEN_TYPE.UNION,
                TOKEN_TYPE.ENUM,
            }:
                nested.append(self.parse_type_declaration())
            else:
                fields.append(self.parse_declaration())
        self.expect(TOKEN_TYPE.RBRACE, "'}'")
        if self.current.type == TOKEN_TYPE.SEMICOLON:
            self.advance()
        return UnionDeclaration(name, tuple(fields), tuple(nested), exported)

    def parse_enum_declaration(self, exported: bool = False) -> EnumDeclaration:
        self.expect(TOKEN_TYPE.ENUM, "'enum'")
        value_type = self.parse_type_spec()
        if value_type.pointer_depth or value_type.is_array or value_type.is_function:
            raise ParseError("an enum value type must be an integer type", self.current)
        name = None
        if self.current.type == TOKEN_TYPE.ID:
            name = self.advance().value or ""
            if name in self.known_type_names:
                raise ParseError(f"duplicate type name {name!r}", self.current)
            self.known_type_names.add(name)
        self.expect(TOKEN_TYPE.LBRACE, "'{'")
        members: list[EnumMember] = []
        while self.current.type not in {TOKEN_TYPE.RBRACE, TOKEN_TYPE.EOF}:
            member = self.expect(TOKEN_TYPE.ID, "an enum member name")
            self.expect(TOKEN_TYPE.EQUAL, "'='")
            value = self.parse_expression()
            self.expect(TOKEN_TYPE.SEMICOLON, "';'")
            members.append(EnumMember(member.value or "", value))
        self.expect(TOKEN_TYPE.RBRACE, "'}'")
        if self.current.type == TOKEN_TYPE.SEMICOLON:
            self.advance()
        return EnumDeclaration(name, value_type, tuple(members), exported)

    def parse_if_statement(self) -> IfStatement:
        branches = []
        self.expect(TOKEN_TYPE.IF, "'if'")
        condition = self.parse_expression()
        branches.append((condition, self.parse_block()))

        else_block = None
        while self.current.type == TOKEN_TYPE.ELSE:
            self.advance()
            if self.current.type == TOKEN_TYPE.IF:
                self.advance()
                condition = self.parse_expression()
                branches.append((condition, self.parse_block()))
            else:
                else_block = self.parse_block()
                break
        return IfStatement(tuple(branches), else_block)

    def parse_declaration(self, exported: bool = False) -> VariableDeclaration:
        type_spec = self.parse_type_spec(allow_qualifiers=True, allow_alignment=True)
        name_token = self.expect(TOKEN_TYPE.ID, "a variable name")
        initializer = None
        if self.current.type == TOKEN_TYPE.EQUAL:
            self.advance()
            aggregate_definition = type_spec.aggregate_definition
            if (
                self.current.type == TOKEN_TYPE.LBRACE
                and aggregate_definition is not None
            ):
                initializer = StructLiteral(None, self.parse_array_literal().elements)
            elif type_spec.is_array and self.current.type == TOKEN_TYPE.LBRACE:
                initializer = self.parse_array_literal()
            else:
                initializer = self.parse_expression()
        self.expect(TOKEN_TYPE.SEMICOLON, "';'")
        return VariableDeclaration(
            type_spec, name_token.value or "", initializer, exported
        )

    def parse_function(self, exported: bool = False) -> FunctionDeclaration:
        self.expect(TOKEN_TYPE.FUNC, "'func'")
        return_type = self.parse_type_spec()
        name = self.expect(TOKEN_TYPE.ID, "a function name")
        self.expect(TOKEN_TYPE.LPAREN, "'('")
        parameters = []
        if self.current.type != TOKEN_TYPE.RPAREN:
            while True:
                parameter_type = self.parse_type_spec()
                parameter_name = self.expect(TOKEN_TYPE.ID, "a parameter name")
                parameters.append(
                    VariableDeclaration(
                        parameter_type, parameter_name.value or "", None
                    )
                )
                if self.current.type != TOKEN_TYPE.COMMA:
                    break
                self.advance()
        self.expect(TOKEN_TYPE.RPAREN, "')'")
        return FunctionDeclaration(
            return_type,
            name.value or "",
            tuple(parameters),
            self.parse_block(),
            exported,
        )

    def parse_type_spec(
        self, allow_qualifiers: bool = False, allow_alignment: bool = False
    ) -> TypeSpec:
        is_const = self.current.type == TOKEN_TYPE.CONST
        if is_const and allow_qualifiers:
            self.advance()
        elif is_const:
            raise ParseError("qualifiers are not allowed in a cast type", self.current)

        function_return = None
        function_parameters = ()
        aggregate_definition = None
        type_token = self.current
        if type_token.type == TOKEN_TYPE.FUNC:
            self.advance()
            function_return = self.parse_type_spec()
            self.expect(TOKEN_TYPE.LPAREN, "'('")
            parameter_types = []
            if self.current.type != TOKEN_TYPE.RPAREN:
                while True:
                    parameter_types.append(self.parse_type_spec())
                    if self.current.type != TOKEN_TYPE.COMMA:
                        break
                    self.advance()
            self.expect(TOKEN_TYPE.RPAREN, "')'")
            function_parameters = tuple(parameter_types)
            type_name = "func"
        elif type_token.type == TOKEN_TYPE.VOID:
            type_name = "void"
            self.advance()
        elif type_token.type == TOKEN_TYPE.INTEGER and type_token.value in {
            "8",
            "16",
            "32",
            "64",
            "128",
        }:
            # Nitro accepts a bare integer width as shorthand for a signed type.
            type_name = f"i{type_token.value}"
            self.advance()
        elif type_token.type == TOKEN_TYPE.STRUCT:
            self.advance()
            self.expect(TOKEN_TYPE.LBRACE, "'{' for an anonymous struct type")
            fields: list[VariableDeclaration] = []
            nested: list[StructDeclaration | UnionDeclaration | EnumDeclaration] = []
            while self.current.type not in {TOKEN_TYPE.RBRACE, TOKEN_TYPE.EOF}:
                if self.current.type in {
                    TOKEN_TYPE.STRUCT,
                    TOKEN_TYPE.UNION,
                    TOKEN_TYPE.ENUM,
                }:
                    nested.append(self.parse_type_declaration())
                else:
                    fields.append(self.parse_declaration())
            self.expect(TOKEN_TYPE.RBRACE, "'}'")
            type_name = self._anonymous_type_name()
            aggregate_definition = StructDeclaration(None, tuple(fields), tuple(nested))
            self.known_type_names.add(type_name)
        elif type_token.type == TOKEN_TYPE.UNION:
            self.advance()
            self.expect(TOKEN_TYPE.LBRACE, "'{' for an anonymous union type")
            fields = []
            nested = []
            while self.current.type not in {TOKEN_TYPE.RBRACE, TOKEN_TYPE.EOF}:
                if self.current.type in {
                    TOKEN_TYPE.STRUCT,
                    TOKEN_TYPE.UNION,
                    TOKEN_TYPE.ENUM,
                }:
                    nested.append(self.parse_type_declaration())
                else:
                    fields.append(self.parse_declaration())
            self.expect(TOKEN_TYPE.RBRACE, "'}'")
            type_name = self._anonymous_type_name()
            aggregate_definition = UnionDeclaration(None, tuple(fields), tuple(nested))
            self.known_type_names.add(type_name)
        elif type_token.type == TOKEN_TYPE.ENUM:
            aggregate_definition = self.parse_enum_declaration()
            if aggregate_definition.name is not None:
                raise ParseError("an inline enum type must be anonymous", type_token)
            type_name = self._anonymous_type_name()
            self.known_type_names.add(type_name)
        elif (
            type_token.type == TOKEN_TYPE.ID
            and type_token.value in self.known_type_names
        ):
            type_name = type_token.value or ""
            self.advance()
        else:
            raise ParseError("expected a known type", type_token)

        pointer_depth = 0
        while self.current.type == TOKEN_TYPE.ASTERISK:
            self.advance()
            pointer_depth += 1

        is_array = False
        array_size = None
        if self.current.type == TOKEN_TYPE.LBRACKET:
            is_array = True
            self.advance()
            if self.current.type != TOKEN_TYPE.RBRACKET:
                size_token = self.expect(TOKEN_TYPE.INTEGER, "an array length or ']'")
                array_size = int(size_token.value or "0", 10)
                if array_size <= 0:
                    raise ParseError("array length must be positive", size_token)
            self.expect(TOKEN_TYPE.RBRACKET, "']'")

        alignment = None
        if allow_alignment and self.current.type == TOKEN_TYPE.COLON:
            self.advance()
            alignment_token = self.expect(TOKEN_TYPE.INTEGER, "an alignment value")
            alignment = int(alignment_token.value or "0", 10)
            if alignment <= 0 or alignment & (alignment - 1) or alignment >= (1 << 29):
                raise ParseError(
                    "alignment must be a power of two less than 1 << 29",
                    alignment_token,
                )

        is_volatile = allow_qualifiers and self.current.type == TOKEN_TYPE.VOLATILE
        if is_volatile:
            self.advance()
        return TypeSpec(
            type_name,
            pointer_depth,
            array_size,
            is_array,
            is_const,
            is_volatile,
            alignment,
            function_return,
            function_parameters,
            aggregate_definition,
        )

    def parse_expression(self) -> Expression:
        return self.parse_logical_or()

    def _parse_binary_level(self, next_level, operators: set[TOKEN_TYPE]) -> Expression:
        expression = next_level()
        while self.current.type in operators:
            operator = self.advance()
            expression = BinaryOperation(expression, operator.type, next_level())
        return expression

    def parse_logical_or(self) -> Expression:
        return self._parse_binary_level(self.parse_logical_xor, _LOGICAL_OR_OPERATORS)

    def parse_logical_xor(self) -> Expression:
        return self._parse_binary_level(self.parse_logical_and, _LOGICAL_XOR_OPERATORS)

    def parse_logical_and(self) -> Expression:
        return self._parse_binary_level(self.parse_equality, _LOGICAL_AND_OPERATORS)

    def parse_equality(self) -> Expression:
        return self._parse_binary_level(self.parse_relational, _EQUALITY_OPERATORS)

    def parse_relational(self) -> Expression:
        return self._parse_binary_level(self.parse_shift, _RELATIONAL_OPERATORS)

    def parse_shift(self) -> Expression:
        return self._parse_binary_level(self.parse_additive, _SHIFT_OPERATORS)

    def parse_additive(self) -> Expression:
        expression = self.parse_multiplicative()
        while self.current.type in _ADDITIVE_OPERATORS:
            operator = self.advance()
            expression = BinaryOperation(
                expression, operator.type, self.parse_multiplicative()
            )
        return expression

    def parse_multiplicative(self) -> Expression:
        expression = self.parse_unary()
        while self.current.type in _MULTIPLICATIVE_OPERATORS:
            operator = self.advance()
            expression = BinaryOperation(expression, operator.type, self.parse_unary())
        return expression

    def parse_unary(self) -> Expression:
        if self.current.type == TOKEN_TYPE.LPAREN and self._looks_like_cast():
            self.advance()
            target = self.parse_type_spec()
            self.expect(TOKEN_TYPE.RPAREN, "')'")
            return Cast(target, self.parse_unary())
        if self.current.type in {TOKEN_TYPE.PLUS, TOKEN_TYPE.MINUS}:
            operator = self.advance()
            return UnaryOperation(operator.type, self.parse_unary())
        if self.current.type in {
            TOKEN_TYPE.BITWISE_AND,
            TOKEN_TYPE.ASTERISK,
            TOKEN_TYPE.LOGICAL_NOT,
        }:
            operator = self.advance()
            if operator.type == TOKEN_TYPE.BITWISE_AND:
                return AddressOf(self.parse_unary())
            operand = self.parse_unary()
            if operator.type == TOKEN_TYPE.ASTERISK and isinstance(
                operand, MemberAccess
            ):
                return self._dereference_member_base(operand)
            return UnaryOperation(operator.type, operand)
        return self.parse_postfix()

    def _dereference_member_base(self, expression: MemberAccess) -> MemberAccess:
        if isinstance(expression.value, MemberAccess):
            value = self._dereference_member_base(expression.value)
        else:
            value = UnaryOperation(TOKEN_TYPE.ASTERISK, expression.value)
        return MemberAccess(value, expression.member)

    def parse_postfix(self) -> Expression:
        expression = self.parse_primary()
        while True:
            if self.current.type == TOKEN_TYPE.PERIOD:
                self.advance()
                member = self.expect(TOKEN_TYPE.ID, "a member name")
                expression = MemberAccess(expression, member.value or "")
            elif self.current.type == TOKEN_TYPE.LPAREN:
                self.advance()
                arguments = []
                if self.current.type != TOKEN_TYPE.RPAREN:
                    while True:
                        arguments.append(self.parse_expression())
                        if self.current.type != TOKEN_TYPE.COMMA:
                            break
                        self.advance()
                self.expect(TOKEN_TYPE.RPAREN, "')'")
                expression = Call(expression, tuple(arguments))
            elif self.current.type == TOKEN_TYPE.LBRACE and isinstance(
                expression, Identifier
            ):
                self.advance()
                values = []
                if self.current.type != TOKEN_TYPE.RBRACE:
                    while True:
                        values.append(self.parse_expression())
                        if self.current.type != TOKEN_TYPE.COMMA:
                            break
                        self.advance()
                self.expect(TOKEN_TYPE.RBRACE, "'}'")
                expression = StructLiteral(expression.name, tuple(values))
            else:
                break
        return expression

    def _looks_like_cast(self) -> bool:
        if self.current.type != TOKEN_TYPE.LPAREN or self.index + 1 >= len(self.tokens):
            return False
        type_token = self.tokens[self.index + 1]
        if type_token.type in {TOKEN_TYPE.VOID, TOKEN_TYPE.FUNC}:
            return True
        return (
            type_token.type == TOKEN_TYPE.ID
            and type_token.value in self.known_type_names
        )

    def parse_array_literal(self) -> ArrayLiteral:
        self.expect(TOKEN_TYPE.LBRACE, "'{'")
        elements = []
        if self.current.type != TOKEN_TYPE.RBRACE:
            while True:
                elements.append(self.parse_expression())
                if self.current.type != TOKEN_TYPE.COMMA:
                    break
                self.advance()
                if self.current.type == TOKEN_TYPE.RBRACE:
                    break
        self.expect(TOKEN_TYPE.RBRACE, "'}'")
        return ArrayLiteral(tuple(elements))

    def parse_primary(self) -> Expression:
        token = self.current
        if token.type in _NUMBER_TOKENS:
            self.advance()
            return NumberLiteral(token.value or "", token.type)
        if token.type == TOKEN_TYPE.BOOLEAN:
            self.advance()
            return BooleanLiteral(token.value == "true")
        if token.type == TOKEN_TYPE.NULL:
            self.advance()
            return NullLiteral()
        if token.type in {TOKEN_TYPE.STRING, TOKEN_TYPE.CHARACTER}:
            self.advance()
            return TextLiteral(token.value or "", token.type)
        if token.type == TOKEN_TYPE.ID:
            self.advance()
            return Identifier(token.value or "")
        if token.type == TOKEN_TYPE.LBRACE:
            return self.parse_array_literal()
        if token.type == TOKEN_TYPE.LPAREN:
            self.advance()
            expression = self.parse_expression()
            self.expect(TOKEN_TYPE.RPAREN, "')'")
            return expression
        if token.type == TOKEN_TYPE.EOF:
            raise ParseError("expected an expression", token)
        raise ParseError(f"expected an expression, got {token.value!r}", token)
