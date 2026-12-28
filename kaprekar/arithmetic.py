def kaprekar_step_arithmetic(n: int) -> int:
    digits = []

    for _ in range(4):
        n, digit = divmod(n, 10)
        digits.append(digit)

    digits.sort()

    d, c, b, a = digits

    return 999 * (a - d) + 90 * (b - c)