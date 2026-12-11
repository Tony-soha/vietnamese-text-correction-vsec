
import random


def generate_error(text):
    chars = list(text)

    # Lay cac vi tri co the thay doi
    positions = [
        i for i, c in enumerate(chars)
        if c.isalpha()
    ]

    if not positions:
        return text

    operation = random.choice([
        "delete",
        "swap",
        "replace"
    ])

    pos = random.choice(positions)

    if operation == "delete":
        chars.pop(pos)

    elif operation == "swap":
        if pos < len(chars) - 1:
            chars[pos], chars[pos + 1] = (
                chars[pos + 1],
                chars[pos]
            )

    elif operation == "replace":
        chars[pos] = random.choice("aeiou")

    return "".join(chars)


if __name__ == "__main__":

    original = "Hôm nay tôi đi học."

    for _ in range(5):
        print(generate_error(original))
