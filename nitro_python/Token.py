from enum import Enum


class TOKEN_TYPE(Enum):

    # special tokens
    NONE = "NONE"
    EOF = "END OF FILE"
    ILLEGAL = "ILLEGAL"

    # single-character tokens
    PLUS = "PLUS"
    MINUS = "MINUS"
    ASTERISK = "ASTERISK"
    SLASH = "SLASH"
    BSLASH = "BSLASH"
    PERCENT = "PERCENT"
    AMPERSAND = "AMPERSAND"
    EQUAL = "EQUAL"
    LPAREN = "LPAREN"
    RPAREN = "RPAREN"
    LBRACE = "LBRACE"
    RBRACE = "RBRACE"
    LBRACKET = "LBRACKET"
    RBRACKET = "RBRACKET"
    COLON = "COLON"
    SEMICOLON = "SEMICOLON"
    COMMA = "COMMA"
    PERIOD = "PERIOD"

    GREATER_THAN = "GREATER_THAN"
    LESSER_THAN = "LESSER_THAN"
    NUMBER_SIGN = "NUMBER_SIGN"
    DOLLAR_SIGN = "DOLLAR_SIGN"
    AT_SIGN = "AT_SIGN"
    QUESTION_MARK = "QUESTION_MARK"
    BITWISE_AND = "BITWISE_AND"
    BITWISE_OR = "BITWISE_OR"
    BITWISE_NOT = "BITWISE_NOT"
    BITWISE_XOR = "BITWISE_XOR"

    # multi-character tokens
    PLUS_EQUAL = "PLUS_EQUAL"
    MINUS_EQUAL = "MINUS_EQUAL"
    ASTERISK_EQUAL = "ASTERISK_EQUAL"
    SLASH_EQUAL = "SLASH_EQUAL"
    IS_EQUAL = "IS_EQUAL"
    IS_NOT_EQUAL = "IS_NOT_EQUAL"
    IS_GREATER_THAN = "IS_GREATER_THAN"
    IS_LESSER_THAN = "IS_LESSER_THAN"
    IS_GREATER_EQUAL = "IS_GREATER_EQUAL"
    IS_LESSER_EQUAL = "IS_LESSER_EQUAL"
    LOGICAL_AND = "LOGICAL_AND"
    LOGICAL_OR = "LOGICAL_OR"
    LOGICAL_NOT = "LOGICAL_NOT"
    LOGICAL_XOR = "LOGICAL_XOR"
    LEFT_BITSHIFT = "LEFT_BITSHIFT"
    RIGHT_BITSHIFT = "RIGHT_BITSHIFT"

    # value tokens
    INTEGER = "INTEGER"
    FLOAT = "FLOAT"
    BINARY = "BINARY"
    OCTAL = "OCTAL"
    HEXADECIMAL = "HEXADECIMAL"
    BOOLEAN = "BOOLEAN"
    CHARACTER = "CHARACTER"
    VOID = "VOID"
    NULL = "NULL"
    ID = "ID"
    STRING = "STRING"

    # keywords
    ENTRY = "ENTRY"
    MODULE = "MODULE"
    IF = "IF"
    ELSE = "ELSE"
    LOOP = "LOOP"
    WHILE = "WHILE"
    FOR = "FOR"
    BREAK = "BREAK"
    CONTINUE = "CONTINUE"
    MATCH = "MATCH"
    CASE = "CASE"
    FUNC = "FUNC"
    INLINE = "INLINE"
    RETURN = "RETURN"
    STRUCT = "STRUCT"
    ENUM = "ENUM"
    UNION = "UNION"
    CONST = "CONST"
    ONCE = "ONCE"
    VOLATILE = "VOLATILE"
    IMPORT = "IMPORT"
    EXPORT = "EXPORT"
    EXPOSE = "EXPOSE"
    FOREIGN = "FOREIGN"
    RAW = "RAW"


class Token:
    def __init__(self, type: TOKEN_TYPE, value: str | None, pos: int) -> None:
        self.type: TOKEN_TYPE = type
        self.value: str | None = value
        self.pos: int = pos

    def __repr__(self) -> str:
        return f"Token(type={self.type.value}, value={self.value}, pos={self.pos})"
