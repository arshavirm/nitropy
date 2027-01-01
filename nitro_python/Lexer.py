from .Token import TOKEN_TYPE, Token

_MULTI_CHARACTER_TOKENS = {
    "+=": TOKEN_TYPE.PLUS_EQUAL,
    "-=": TOKEN_TYPE.MINUS_EQUAL,
    "*=": TOKEN_TYPE.ASTERISK_EQUAL,
    "/=": TOKEN_TYPE.SLASH_EQUAL,
    "==": TOKEN_TYPE.IS_EQUAL,
    "!=": TOKEN_TYPE.IS_NOT_EQUAL,
    ">=": TOKEN_TYPE.IS_GREATER_EQUAL,
    "<=": TOKEN_TYPE.IS_LESSER_EQUAL,
    "<<": TOKEN_TYPE.LEFT_BITSHIFT,
    ">>": TOKEN_TYPE.RIGHT_BITSHIFT,
    "&&": TOKEN_TYPE.LOGICAL_AND,
    "||": TOKEN_TYPE.LOGICAL_OR,
    "^^": TOKEN_TYPE.LOGICAL_XOR,
}

_SINGLE_CHARACTER_TOKENS = {
    "+": TOKEN_TYPE.PLUS,
    "-": TOKEN_TYPE.MINUS,
    "*": TOKEN_TYPE.ASTERISK,
    "/": TOKEN_TYPE.SLASH,
    "\\": TOKEN_TYPE.BSLASH,
    "%": TOKEN_TYPE.PERCENT,
    "&": TOKEN_TYPE.BITWISE_AND,
    "|": TOKEN_TYPE.BITWISE_OR,
    "~": TOKEN_TYPE.BITWISE_NOT,
    "^": TOKEN_TYPE.BITWISE_XOR,
    "=": TOKEN_TYPE.EQUAL,
    "(": TOKEN_TYPE.LPAREN,
    ")": TOKEN_TYPE.RPAREN,
    "{": TOKEN_TYPE.LBRACE,
    "}": TOKEN_TYPE.RBRACE,
    "[": TOKEN_TYPE.LBRACKET,
    "]": TOKEN_TYPE.RBRACKET,
    ":": TOKEN_TYPE.COLON,
    ";": TOKEN_TYPE.SEMICOLON,
    ",": TOKEN_TYPE.COMMA,
    ".": TOKEN_TYPE.PERIOD,
    ">": TOKEN_TYPE.GREATER_THAN,
    "<": TOKEN_TYPE.LESSER_THAN,
    "#": TOKEN_TYPE.NUMBER_SIGN,
    "$": TOKEN_TYPE.DOLLAR_SIGN,
    "@": TOKEN_TYPE.AT_SIGN,
    "!": TOKEN_TYPE.LOGICAL_NOT,
    "?": TOKEN_TYPE.QUESTION_MARK,
}

_VALUE_KEYWORDS = {
    "true": TOKEN_TYPE.BOOLEAN,
    "false": TOKEN_TYPE.BOOLEAN,
    "null": TOKEN_TYPE.NULL,
    "void": TOKEN_TYPE.VOID,
    "const": TOKEN_TYPE.CONST,
    "volatile": TOKEN_TYPE.VOLATILE,
    "once": TOKEN_TYPE.ONCE,
    "inline": TOKEN_TYPE.INLINE,
    "entry": TOKEN_TYPE.ENTRY,
    "if": TOKEN_TYPE.IF,
    "match": TOKEN_TYPE.MATCH,
    "case": TOKEN_TYPE.CASE,
    "while": TOKEN_TYPE.WHILE,
    "for": TOKEN_TYPE.FOR,
    "loop": TOKEN_TYPE.LOOP,
    "break": TOKEN_TYPE.BREAK,
    "continue": TOKEN_TYPE.CONTINUE,
    "else": TOKEN_TYPE.ELSE,
    "module": TOKEN_TYPE.MODULE,
    "import": TOKEN_TYPE.IMPORT,
    "export": TOKEN_TYPE.EXPORT,
    "expose": TOKEN_TYPE.EXPOSE,
    "foreign": TOKEN_TYPE.FOREIGN,
    "func": TOKEN_TYPE.FUNC,
    "return": TOKEN_TYPE.RETURN,
    "struct": TOKEN_TYPE.STRUCT,
    "union": TOKEN_TYPE.UNION,
    "enum": TOKEN_TYPE.ENUM,
    "raw": TOKEN_TYPE.RAW,
}


def _is_identifier_start(char: str) -> bool:
    return char == "_" or char.isalpha()


def _is_identifier_continue(char: str) -> bool:
    return _is_identifier_start(char) or char.isdigit()


class Lexer:
    def __init__(self, source: str) -> None:
        self.source: str = source
        self.preprocess_source()
        self.index: int = 0
        self.tokens: list[Token] = []

    def preprocess_source(self) -> None:
        self.source = self.source.encode("utf-8").decode("utf-8")

        if self.source.startswith("#!"):
            _, separator, self.source = self.source.partition("\n")
            if not separator:
                self.source = ""

    def next_token(self) -> Token:
        while self.index < len(self.source):
            if self.source[self.index] in " \t\r\n":
                self.index += 1
                continue
            if self.source.startswith("//", self.index):
                newline = self.source.find("\n", self.index + 2)
                self.index = len(self.source) if newline < 0 else newline + 1
                continue
            if self.source.startswith("/*", self.index):
                start = self.index
                end = self.source.find("*/", self.index + 2)
                if end < 0:
                    self.index = len(self.source)
                    return Token(
                        TOKEN_TYPE.ILLEGAL, self.source[start : self.index], start
                    )
                self.index = end + 2
                continue
            break

        if self.index >= len(self.source):
            return Token(TOKEN_TYPE.EOF, None, self.index)

        start = self.index
        char = self.source[self.index]

        if _is_identifier_start(char):
            self.index += 1
            while self.index < len(self.source) and _is_identifier_continue(
                self.source[self.index]
            ):
                self.index += 1
            value = self.source[start : self.index]
            token_type = _VALUE_KEYWORDS.get(value, TOKEN_TYPE.ID)
            return Token(token_type, value, start)

        if char.isdigit():
            if self.source.startswith(("0b", "0o", "0x"), self.index):
                prefix = self.source[self.index + 1].lower()
                valid_digits = {
                    "b": "01",
                    "o": "01234567",
                    "x": "0123456789abcdefABCDEF",
                }[prefix]
                self.index += 2
                digits_start = self.index
                while (
                    self.index < len(self.source)
                    and self.source[self.index] in valid_digits
                ):
                    self.index += 1
                if self.index == digits_start:
                    while self.index < len(self.source) and _is_identifier_continue(
                        self.source[self.index]
                    ):
                        self.index += 1
                    return Token(
                        TOKEN_TYPE.ILLEGAL, self.source[start : self.index], start
                    )
                if self.index < len(self.source) and _is_identifier_continue(
                    self.source[self.index]
                ):
                    while self.index < len(self.source) and _is_identifier_continue(
                        self.source[self.index]
                    ):
                        self.index += 1
                    return Token(
                        TOKEN_TYPE.ILLEGAL, self.source[start : self.index], start
                    )
                token_type = {
                    "b": TOKEN_TYPE.BINARY,
                    "o": TOKEN_TYPE.OCTAL,
                    "x": TOKEN_TYPE.HEXADECIMAL,
                }[prefix]
                return Token(token_type, self.source[start : self.index], start)

            while self.index < len(self.source) and self.source[self.index].isdigit():
                self.index += 1

            if (
                self.index + 1 < len(self.source)
                and self.source[self.index] == "."
                and self.source[self.index + 1].isdigit()
            ):
                self.index += 1
                while (
                    self.index < len(self.source) and self.source[self.index].isdigit()
                ):
                    self.index += 1
                return Token(TOKEN_TYPE.FLOAT, self.source[start : self.index], start)

            return Token(TOKEN_TYPE.INTEGER, self.source[start : self.index], start)

        if char == '"':
            self.index += 1
            while self.index < len(self.source):
                current = self.source[self.index]
                if current == '"':
                    self.index += 1
                    return Token(
                        TOKEN_TYPE.STRING, self.source[start : self.index], start
                    )
                if current in "\r\n":
                    return Token(
                        TOKEN_TYPE.ILLEGAL, self.source[start : self.index], start
                    )
                if current == "\\":
                    self.index += 1
                    if (
                        self.index >= len(self.source)
                        or self.source[self.index] in "\r\n"
                    ):
                        return Token(
                            TOKEN_TYPE.ILLEGAL, self.source[start : self.index], start
                        )
                self.index += 1
            return Token(TOKEN_TYPE.ILLEGAL, self.source[start : self.index], start)

        if char == "'":
            self.index += 1
            if self.index >= len(self.source) or self.source[self.index] in "\r\n'":
                if self.index < len(self.source) and self.source[self.index] == "'":
                    self.index += 1
                return Token(TOKEN_TYPE.ILLEGAL, self.source[start : self.index], start)
            if self.source[self.index] == "\\":
                self.index += 1
                if self.index >= len(self.source) or self.source[self.index] in "\r\n":
                    return Token(
                        TOKEN_TYPE.ILLEGAL, self.source[start : self.index], start
                    )
            self.index += 1
            if self.index >= len(self.source) or self.source[self.index] != "'":
                while (
                    self.index < len(self.source)
                    and self.source[self.index] not in "'\r\n"
                ):
                    self.index += 1
                if self.index < len(self.source) and self.source[self.index] == "'":
                    self.index += 1
                return Token(TOKEN_TYPE.ILLEGAL, self.source[start : self.index], start)
            self.index += 1
            return Token(TOKEN_TYPE.CHARACTER, self.source[start : self.index], start)

        symbol = self.source[self.index : self.index + 2]
        token_type = _MULTI_CHARACTER_TOKENS.get(symbol)
        if token_type is not None:
            self.index += 2
            return Token(token_type, symbol, start)

        token_type = _SINGLE_CHARACTER_TOKENS.get(char)
        self.index += 1
        if token_type is not None:
            return Token(token_type, char, start)

        return Token(TOKEN_TYPE.ILLEGAL, char, start)

    def tokenize(self) -> list[Token]:
        while True:
            token = self.next_token()

            if token.type == TOKEN_TYPE.ILLEGAL:
                raise LexerError(token)

            self.tokens.append(token)
            if token.type == TOKEN_TYPE.EOF:
                break

        return self.tokens


class LexerError(Exception):
    def __init__(self, token: Token) -> None:
        self.token = token
        if token.value and token.value.startswith("/*"):
            message = "unterminated multiline comment"
        else:
            message = f"illegal token {token.value!r}"
        self.message = message
        super().__init__(f"{message} at index {token.pos}")
