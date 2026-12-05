"""Общая обработка пробелов в SQL."""


def normalize_sql_whitespace(text: str, *, cut_chars: str = "") -> str:
    """Обрезает SQL и схлопывает пробелы вне кавычек."""
    result: list[str] = []
    quote: str | None = None
    escaped = False
    pending_space = False
    for char in text:
        if quote is not None:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in cut_chars:
            break
        elif char.isspace():
            pending_space = bool(result)
        else:
            if pending_space:
                result.append(" ")
                pending_space = False
            result.append(char)
            if char in "'\"":
                quote = char
    return "".join(result)
