from .AST import (
    AddressOf, ArrayLiteral, BinaryOperation, BooleanLiteral, Cast, Expression,
    EntryPoint, Identifier, NullLiteral, NumberLiteral, Program, TextLiteral, TypeSpec,
    Block, IfStatement, ImportDeclaration, MemberAccess, ModuleDeclaration,
    UnaryOperation, VariableDeclaration,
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
    "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64",
    "i128", "u128", "f32", "f64", "bool", "isize", "usize",
}
_LOGICAL_OR_OPERATORS = {TOKEN_TYPE.LOGICAL_OR}
_LOGICAL_XOR_OPERATORS = {TOKEN_TYPE.LOGICAL_XOR}
_LOGICAL_AND_OPERATORS = {TOKEN_TYPE.LOGICAL_AND}
_EQUALITY_OPERATORS = {TOKEN_TYPE.IS_EQUAL, TOKEN_TYPE.IS_NOT_EQUAL}
_RELATIONAL_OPERATORS = {
    TOKEN_TYPE.LESSER_THAN, TOKEN_TYPE.IS_LESSER_EQUAL,
    TOKEN_TYPE.GREATER_THAN, TOKEN_TYPE.IS_GREATER_EQUAL,
}
_SHIFT_OPERATORS = {TOKEN_TYPE.LEFT_BITSHIFT, TOKEN_TYPE.RIGHT_BITSHIFT}
_ADDITIVE_OPERATORS = {TOKEN_TYPE.PLUS, TOKEN_TYPE.MINUS}
_MULTIPLICATIVE_OPERATORS = {
    TOKEN_TYPE.ASTERISK, TOKEN_TYPE.SLASH, TOKEN_TYPE.PERCENT,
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
        return (self.current.type == TOKEN_TYPE.CONST or
                self.current.type == TOKEN_TYPE.VOID or
                (self.current.type == TOKEN_TYPE.ID and self.current.value in _TYPE_NAMES))

    def _starts_program(self) -> bool:
        return (self._starts_declaration() or
                self.current.type in {TOKEN_TYPE.ENTRY, TOKEN_TYPE.IF,
                                      TOKEN_TYPE.IMPORT, TOKEN_TYPE.MODULE,
                                      TOKEN_TYPE.EXPORT})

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
        if self.current.type == TOKEN_TYPE.EXPORT:
            self.advance()
            if self.current.type == TOKEN_TYPE.MODULE:
                return self.parse_module(exported=True)
            if self._starts_declaration():
                return self.parse_declaration(exported=True)
            raise ParseError("expected a declaration or module after 'export'", self.current)
        if self.current.type == TOKEN_TYPE.IMPORT:
            return self.parse_import()
        if self.current.type == TOKEN_TYPE.MODULE:
            return self.parse_module()
        if self.current.type == TOKEN_TYPE.IF:
            return self.parse_if_statement()
        if self._starts_declaration():
            return self.parse_declaration()
        raise ParseError("expected a declaration, import, module, or if statement", self.current)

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
            if type_spec.is_array and self.current.type == TOKEN_TYPE.LBRACE:
                initializer = self.parse_array_literal()
            else:
                initializer = self.parse_expression()
        self.expect(TOKEN_TYPE.SEMICOLON, "';'")
        return VariableDeclaration(type_spec, name_token.value or "", initializer, exported)

    def parse_type_spec(self, allow_qualifiers: bool = False,
                        allow_alignment: bool = False) -> TypeSpec:
        is_const = self.current.type == TOKEN_TYPE.CONST
        if is_const and allow_qualifiers:
            self.advance()
        elif is_const:
            raise ParseError("qualifiers are not allowed in a cast type", self.current)

        type_token = self.current
        if type_token.type == TOKEN_TYPE.VOID:
            type_name = "void"
            self.advance()
        elif type_token.type == TOKEN_TYPE.ID and type_token.value in _TYPE_NAMES:
            type_name = type_token.value or ""
            self.advance()
        else:
            raise ParseError("expected a primitive type", type_token)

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
                raise ParseError("alignment must be a power of two less than 1 << 29", alignment_token)

        is_volatile = allow_qualifiers and self.current.type == TOKEN_TYPE.VOLATILE
        if is_volatile:
            self.advance()
        return TypeSpec(type_name, pointer_depth, array_size, is_array,
                        is_const, is_volatile, alignment)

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
            expression = BinaryOperation(expression, operator.type, self.parse_multiplicative())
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
        if self.current.type in {TOKEN_TYPE.BITWISE_AND, TOKEN_TYPE.ASTERISK,
                                 TOKEN_TYPE.LOGICAL_NOT}:
            operator = self.advance()
            if operator.type == TOKEN_TYPE.BITWISE_AND:
                return AddressOf(self.parse_unary())
            return UnaryOperation(operator.type, self.parse_unary())
        return self.parse_postfix()

    def parse_postfix(self) -> Expression:
        expression = self.parse_primary()
        while self.current.type == TOKEN_TYPE.PERIOD:
            self.advance()
            member = self.expect(TOKEN_TYPE.ID, "a member name")
            expression = MemberAccess(expression, member.value or "")
        return expression

    def _looks_like_cast(self) -> bool:
        if self.current.type != TOKEN_TYPE.LPAREN or self.index + 1 >= len(self.tokens):
            return False
        type_token = self.tokens[self.index + 1]
        if type_token.type == TOKEN_TYPE.VOID:
            return True
        return type_token.type == TOKEN_TYPE.ID and type_token.value in _TYPE_NAMES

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
