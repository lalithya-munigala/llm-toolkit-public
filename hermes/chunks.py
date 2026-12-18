def split_message(text: str, limit: int = 4000) -> list[str]:
    """Split text into parts of at most `limit` characters, markers included.

    Cuts at a newline or sentence end when there is one; adds "(i/N)" to each part when there are several.
    """
    text = text.strip()
    if len(text) <= limit:
        return [text]

    room = limit - 12  # space kept free for the marker, for example "\n(12/34)"
    parts = []
    rest = text
    while len(rest) > room:
        newline = rest.rfind("\n", 0, room)
        sentence = rest.rfind(". ", 0, room)
        cut = max(newline, sentence + 1 if sentence != -1 else -1)
        if cut < room // 2:  # no good place to cut: try a space, then cut hard
            cut = rest.rfind(" ", 0, room)
        if cut < room // 2:
            cut = room
        parts.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        parts.append(rest)

    total = len(parts)
    return [f"{p}\n({i}/{total})" for i, p in enumerate(parts, start=1)]