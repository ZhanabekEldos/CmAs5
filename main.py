import math
from typing import Callable

def _linspace(a: float, b: float, n: int):
    h = (b - a) / n
    return [a + i*h for i in range(n+1)], h

# 1)  Newton – Cotes integration formula
def newton_cotes_closed(f: Callable[[float], float], a: float, b: float, n: int) -> float:

    if n < 1:
        raise ValueError("n must be >= 1")

    xs, h = _linspace(a, b, n)

    def poly_mul(p, q):
        r = [0.0] * (len(p) + len(q) - 1)
        for i, pi in enumerate(p):
            for j, qj in enumerate(q):
                r[i+j] += pi * qj
        return r

    def poly_int(p):
        total = 0.0
        for k, ck in enumerate(p):
            total += ck * (n ** (k+1)) / (k+1)
        return total

    weights = []
    for i in range(n+1):
        p = [1.0]  # polynomial 1
        denom = 1.0
        for j in range(n+1):
            if j == i:
                continue
            p = poly_mul(p, [-float(j), 1.0])  # (t - j)
            denom *= (i - j)
        p = [ck / denom for ck in p]
        w_i = poly_int(p)
        weights.append(w_i)

    return h * sum(weights[i] * f(xs[i]) for i in range(n+1))

# 2) Trapezoidal rule
def trapezoidal(f: Callable[[float], float], a: float, b: float, n: int) -> float:
    if n < 1:
        raise ValueError("n must be >= 1")
    xs, h = _linspace(a, b, n)
    s = 0.5 * (f(xs[0]) + f(xs[-1]))
    s += sum(f(x) for x in xs[1:-1])
    return h * s


# 3) Simpson’s one-third rule
def simpson_one_third(f: Callable[[float], float], a: float, b: float, n: int) -> float:
    if n < 2 or n % 2 != 0:
        raise ValueError("Simpson 1/3 requires n even and >= 2")
    xs, h = _linspace(a, b, n)
    s = f(xs[0]) + f(xs[-1])
    s += 4 * sum(f(xs[i]) for i in range(1, n, 2))
    s += 2 * sum(f(xs[i]) for i in range(2, n, 2))
    return (h / 3) * s

# 4) 4. Simpson’s three-eighth rule
def simpson_three_eighth(f: Callable[[float], float], a: float, b: float, n: int) -> float:
    if n < 3 or n % 3 != 0:
        raise ValueError("Simpson 3/8 requires n multiple of 3 and >= 3")
    xs, h = _linspace(a, b, n)
    s = f(xs[0]) + f(xs[-1])
    for i in range(1, n):
        if i % 3 == 0:
            s += 2 * f(xs[i])
        else:
            s += 3 * f(xs[i])
    return (3 * h / 8) * s


# 5) Boole's rule
def boole(f: Callable[[float], float], a: float, b: float, n: int) -> float:
    if n < 4 or n % 4 != 0:
        raise ValueError("Boole requires n multiple of 4 and >= 4")
    xs, h = _linspace(a, b, n)
    total = 0.0
    # apply per block of 4 subintervals
    for k in range(0, n, 4):
        x0, x1, x2, x3, x4 = xs[k:k+5]
        total += (2*h/45) * (7*f(x0) + 32*f(x1) + 12*f(x2) + 32*f(x3) + 7*f(x4))
    return total


# 6) Weddle's rule
def weddle(f: Callable[[float], float], a: float, b: float, n: int) -> float:
    if n < 6 or n % 6 != 0:
        raise ValueError("Weddle requires n multiple of 6 and >= 6")
    xs, h = _linspace(a, b, n)
    total = 0.0
    for k in range(0, n, 6):
        x0, x1, x2, x3, x4, x5, x6 = xs[k:k+7]
        total += (3*h/10) * (1*f(x0) + 5*f(x1) + 1*f(x2) + 6*f(x3) + 1*f(x4) + 5*f(x5) + 1*f(x6))
    return total


# Example usage
if __name__ == "__main__":
    f = lambda x: math.sin(x)
    a, b = 0.0, math.pi

    print("Exact:", 2.0)

    print("Newton–Cotes n=2 (Simpson 1/3 one-panel):", newton_cotes_closed(f, a, b, n=2))
    print("Trapezoid n=100:", trapezoidal(f, a, b, n=100))
    print("Simpson 1/3 n=100:", simpson_one_third(f, a, b, n=100))
    print("Simpson 3/8 n=99:", simpson_three_eighth(f, a, b, n=99))
    print("Boole n=100:", boole(f, a, b, n=100))
    print("Weddle n=102:", weddle(f, a, b, n=102))
