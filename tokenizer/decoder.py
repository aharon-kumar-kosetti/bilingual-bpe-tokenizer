def decode(ids, model):
    data = bytearray()
    for token in ids:
        if type(token) is not int or not 0 <= token < 256 + len(model.merges):
            raise ValueError(f"Invalid ordinary token: {token!r}")
        # Expand only requested tokens. Push the right child first (LIFO).
        stack = [token]
        while stack:
            current = stack.pop()
            if current < 256:
                data.append(current)
            else:
                left, right = model.merges[current - 256]
                stack.extend((right, left))
    return data.decode("utf-8")


def decode_messages(ids, model):
    roles = {model.controls[name]: name for name in ("system", "user", "assistant")}
    result = []
    role = None
    content = []
    for token in ids:
        if type(token) is not int:
            raise ValueError("Expected an integer ID")
        if role is None:
            if token not in roles:
                raise ValueError("Expected a role")
            role = roles[token]
        elif token == model.controls["end_of_text"]:
            result.append((role, decode(content, model)))
            content.clear()
            role = None
        else:
            content.append(token)
    if role is not None:
        raise ValueError("Unterminated message")
    return result
