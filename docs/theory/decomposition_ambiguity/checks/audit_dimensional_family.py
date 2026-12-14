#!/opt/anaconda3/bin/python
"""Audit the dimensional formulas by reading their actual LaTeX right sides.

Run with /opt/anaconda3/bin/python. No derivation source is modified.
The small parser handles only the algebraic LaTeX used in these equations;
unrecognized commands fail rather than being silently discarded. The four
original invariance equations are read from 01, the general family from
02/03, and both restricted families from 04. All checks keep Sigma_0,
Delta_D1pi, Delta_Dpi and M_D1 arbitrary, with M_D1 nonzero.
"""
from pathlib import Path
import re
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr, standard_transformations,
    implicit_multiplication_application, convert_xor,
)

ROOT = Path(__file__).resolve().parents[1]
TEXT = {p.name: p.read_text() for p in ROOT.glob("*.tex")}
parsed = []
s, t, u, x = sp.symbols("s t u x")
M = sp.Symbol("MD1", nonzero=True)
Sigma, Delta1, Delta = sp.symbols("Sigma0 DeltaD1pi DeltaDpi")
params = sp.symbols("c0 c1 b0 e0 e1 d0 d1 d2 w0 w1 v0 v1 v2")
c0, c1, b0, e0, e1, d0, d1, d2, w0, w1, v0, v1, v2 = params
A, B, C = sp.symbols("A B C")
alpha, beta, gamma, eta, zeta = sp.symbols("alpha beta gamma eta zeta")
symbols = [s, t, u, x, M, Sigma, Delta1, Delta, *params,
           A, B, C, alpha, beta, gamma, eta, zeta]
local = {str(z): z for z in symbols}
local["sqrt"] = sp.sqrt
replacements = {
    r"M_{D_1}": "MD1",
    r"\Sigma_0": "Sigma0",
    r"\Delta_{D_1\pi}": "DeltaD1pi",
    r"\Delta_{D\pi}": "DeltaDpi",
    r"\alpha": "alpha", r"\beta": "beta",
    r"\gamma": "gamma", r"\eta": "eta", r"\zeta": "zeta",
}
for z in params:
    name = str(z)
    replacements[name[0] + "_" + name[1:]] = name


def group(text, pos):
    """Read one TeX argument (braced, command, letter, or digit)."""
    while pos < len(text) and text[pos].isspace():
        pos += 1
    if text[pos] == "{":
        depth, end = 1, pos + 1
        while depth:
            if text[end] == "{": depth += 1
            if text[end] == "}": depth -= 1
            end += 1
        return text[pos + 1:end - 1], end
    if text[pos] == "\\":
        found = re.match(r"\\[A-Za-z]+", text[pos:])
        assert found, text[pos:]
        return found.group(), pos + len(found.group())
    # Bare TeX numeric arguments are single digits: \frac43 means 4/3.
    return text[pos], pos + 1


def unbox(text):
    while r"\boxed" in text:
        start = text.index(r"\boxed")
        inner, end = group(text, start + len(r"\boxed"))
        text = text[:start] + inner + text[end:]
    return text


def equation_rows(filename, label):
    text = TEXT[filename]
    end = text.index(r"\label{" + label + "}")
    openings = list(re.finditer(r"\\begin\{(?:align|equation)\}", text[:end]))
    assert openings, label
    raw = unbox(text[openings[-1].end():end])
    raw = re.sub(r"\\(?:begin|end)\{aligned\}", "", raw)
    raw = re.sub(r"\\(?:notag|nonumber)\b", "", raw)
    raw = re.sub(r"\\hspace\{[^}]+\}", "", raw)
    raw = re.sub(r"\\label\{[^}]+\}", "", raw)
    raw = re.sub(r"\\\\\*?(?:\[[^]]*\])?", "<ROW>", raw)
    raw = re.sub(r",\s*&?\s*(?=\\delta)", "<ROW>", raw)
    raw = re.sub(r",\s*\\qquad\s*", "<ROW>", raw)
    raw = raw.replace("&", "")
    rows = []
    for line in raw.split("<ROW>"):
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        if "=" in line:
            parts = line.split("=")
            for lhs in parts[:-1]:
                rows.append([re.sub(r"\s+", "", lhs), parts[-1]])
        else:
            assert rows, (label, line)
            rows[-1][1] += " " + line
    return rows


def tex_to_expr(raw, extra=None):
    text = raw.strip().rstrip(",.;")
    text = text.replace("{}", "")
    text = re.sub(r"\\(?:left|right|Biggl|Biggr|Bigl|Bigr|Bigg|bigl|bigr|big|Big)\b", "", text)
    text = re.sub(r"\\(?:quad|qquad|,|!|;|:)", " ", text)

    def convert(text):
        out, pos = "", 0
        while pos < len(text):
            if text.startswith(r"\frac", pos):
                top, end = group(text, pos + 5)
                bottom, pos = group(text, end)
                out += "((" + convert(top) + ")/(" + convert(bottom) + "))"
            elif text.startswith(r"\sqrt", pos):
                inside, pos = group(text, pos + 5)
                out += "sqrt(" + convert(inside) + ")"
            else:
                out += text[pos]
                pos += 1
        return out

    # Replace function calls before converting their braces and fractions.
    rules = dict(replacements)
    if extra: rules.update(extra)
    for old in sorted(rules, key=len, reverse=True):
        text = text.replace(old, " " + rules[old] + " ")
    # Fraction arguments such as \frac\eta2 need a brace after replacements.
    for key in ("alpha", "beta", "gamma", "eta", "zeta"):
        text = re.sub(r"(\\frac)\s+" + key + r"\s+", r"\1{" + key + "}", text)
    text = convert(text)
    text = text.replace("{", "(").replace("}", ")")
    text = text.replace("[", "(").replace("]", ")")
    assert "\\" not in text and "=" not in text, (raw, text)
    result = parse_expr(text, local_dict=local,
                        transformations=standard_transformations +
                        (implicit_multiplication_application, convert_xor))
    assert not result.atoms(sp.Function), (raw, result)
    return sp.expand(result)


def rhs(filename, label, lhs, extra=None):
    target = re.sub(r"\s+", "", lhs)
    candidates = [r for l, r in equation_rows(filename, label) if l == target]
    assert candidates, (filename, label, lhs, equation_rows(filename, label))
    result = tex_to_expr(candidates[-1], extra)
    parsed.append((filename, label, lhs))
    return result


def zero(value, name):
    result = sp.cancel(value)
    assert result == 0, (name, sp.factor(result))


EVEN = "02_even_sector.tex"
ODD = "03_odd_sector.tex"
GAUGE = "04_restrictions_gauges.tex"
E = [rhs(EVEN, "amb:even-E0-solution", "E_0(x)"),
     rhs(EVEN, "amb:even-E1-solution", "E_1(x)"),
     rhs(EVEN, "amb:even-transverse-solution", r"\widetilde E_1(x)")]
O = [rhs(ODD, "amb:odd-O0", "O_0(x)"),
     rhs(ODD, "amb:odd-O1", "O_1(x)"),
     rhs(ODD, "amb:odd-Otilde", r"\widetilde O_1(x)")]
direct_lhs = [r"\delta\mathcal M_0(s)", r"\delta\mathcal M_1(s)",
              r"\delta\widetilde{\mathcal M}_1(s)"]
direct = [rhs(EVEN, "amb:even-M0-solution", direct_lhs[0]),
          rhs(ODD, "amb:odd-M1", direct_lhs[1]),
          rhs(ODD, "amb:odd-Mtilde", direct_lhs[2])]
zero(rhs(EVEN, "amb:even-M0-expanded", direct_lhs[0]) - direct[0],
     "two displayed even direct-shift formulas")
half = [sp.expand(e/sp.sqrt(6) - o) for e, o in zip(E, O)]
threehalf = [sp.expand(e/sp.sqrt(6) + o/2) for e, o in zip(E, O)]
functions = direct + half + threehalf

# Read the four original equations, including all signs and crossing weights.
call_rules = {}
call_symbols = {}
for idx, lhs in enumerate(direct_lhs):
    name = "directcall" + str(idx)
    call_rules[lhs] = name
    call_symbols[name] = sp.Symbol(name)
for iso, word in [("1/2", "half"), ("3/2", "threehalf")]:
    for index, macro in enumerate([r"\delta\mathcal D_0", r"\delta\mathcal D_1",
                                   r"\delta\widetilde{\mathcal D}_1"]):
        for var in [t, u]:
            name = word + str(index) + str(var)
            call_rules[macro + "^{" + iso + "}(" + str(var) + ")"] = name
            call_symbols[name] = sp.Symbol(name)
local.update(call_symbols)
original = [rhs("01_invariance.tex", "amb:invariance-" + part, "0", call_rules)
            for part in ["A0", "B0", "A1", "B1"]]


def original_four(family):
    substitutions = {call_symbols["directcall" + str(i)]: family[i] for i in range(3)}
    for word, crossed in [("half", family[3:6]), ("threehalf", family[6:9])]:
        for i, fun in enumerate(crossed):
            for var in [t, u]:
                substitutions[call_symbols[word + str(i) + str(var)]] = fun.subs(x, var)
    return [sp.expand(z.subs(substitutions, simultaneous=True).subs(u, Sigma-s-t))
            for z in original]


for name, expression in zip(["A0", "B0", "A1", "B1"], original_four(functions)):
    zero(expression, "full family in original " + name)
print("PASS: LaTeX-derived dimensional 13-parameter family annihilates all four LaTeX-derived original form factors.")


def coefficients(fun, var):
    # Every audited function has at most a simple pole at zero.
    poly = sp.Poly(sp.expand(var*fun), var)
    return {power[0]-1: coefficient for power, coefficient in poly.terms()}


def function_equations(family):
    result = []
    for i, fun in enumerate(family):
        result.extend(coefficients(fun, s if i < 3 else x).values())
    return result


def rank(equations, variables=params):
    return sp.linear_eq_to_matrix(equations, variables)[0].rank()


assert rank(function_equations(functions)) == 13
print("PASS: exact symbolic parameter-to-function rank is 13; the five even and eight odd directions are independent.")


def degree_constraints(bounds):
    result = []
    for i, (fun, maximum) in enumerate(zip(functions, bounds)):
        result += [value for power, value in coefficients(fun, s if i < 3 else x).items()
                   if power > maximum]
    return result


regular = [sp.expand(fun).coeff(x, -1) for fun in functions[3:]]
n3 = degree_constraints([2, 1, 2, 2, 0, 1, 2, 0, 1])
n2 = degree_constraints([1, 0, 1, 1, -1, 0, 1, -1, 0])
taylor = [sp.expand(half[0]).coeff(x, 0), sp.expand(threehalf[0]).coeff(x, 0),
          sp.expand(threehalf[0]).coeff(x, 1),
          sp.expand(half[2]).coeff(x, 0), sp.expand(threehalf[2]).coeff(x, 0)]
assert [13-rank(eq) for eq in [regular, regular+n3, regular+n3+taylor]] == [9, 8, 3]
assert 13-rank(regular+n2) == 5
assert 13-rank(regular+n2+taylor) == 0
assert 13-rank(regular+n3+taylor+n2) == 0
extra_n3 = [sp.expand(threehalf[1]).coeff(x, 0),
            sp.expand(threehalf[2]).coeff(x, 1),
            sp.expand(threehalf[0]).coeff(x, 2)]
assert 13-rank(regular+n3+taylor+extra_n3) == 0
print("PASS: exact restrictions give 13 -> regular 9 -> n=3 degree class 8 -> five Taylor conditions 3 -> either gauge 0.")
print("PASS: alternative n=2 route gives 13 -> regular/degree class 5 -> five Taylor conditions 0.")

# Obtain the restricted substitutions by solving the independently extracted
# family, then compare the equations printed in 04 rather than copying them.
dependent = [c0, e0, d0, v0, d2, e1, v1, b0, w0, w1]
solutions = sp.solve(regular+n3+taylor, dependent, dict=True)
assert len(solutions) == 1 and len(solutions[0]) == 10
restricted = solutions[0]
zero(rhs(GAUGE, "gauge:b0-w0", "w_0") - restricted[w0], "printed w0 condition")
zero(rhs(GAUGE, "gauge:w1", "w_1") - restricted[w1], "printed w1 condition")
abc_inverse = {p: rhs(GAUGE, "gauge:ABC-inverse", tex)
               for p, tex in [(c1, "c_1"), (d1, "d_1"), (v2, "v_2")]}
for target in [A, B, C]:
    forward = rhs(GAUGE, "gauge:ABC-forward", str(target))
    zero(forward.subs(abc_inverse, simultaneous=True)-target, "ABC inverse " + str(target))
abc_from_general = [sp.expand(fun.subs(restricted, simultaneous=True)
                              .subs(abc_inverse, simultaneous=True)) for fun in functions]
cross_lhs = []
for iso in ["1/2", "3/2"]:
    cross_lhs.extend([r"\delta\mathcal D_0^{" + iso + "}(x)",
                      r"\delta\mathcal D_1^{" + iso + "}(x)",
                      r"\delta\widetilde{\mathcal D}_1^{" + iso + "}(x)"])
abc_printed = [rhs(GAUGE, label, lhs) for label, lhs in zip(
    ["gauge:ABC-M0", "gauge:ABC-M1", "gauge:ABC-Mt1"], direct_lhs)]
abc_printed += [rhs(GAUGE, "gauge:ABC-crossed", lhs) for lhs in cross_lhs]
for i, (derived, printed) in enumerate(zip(abc_from_general, abc_printed)):
    zero(derived-printed, "printed ABC function " + str(i))
for i, expression in enumerate(original_four(abc_printed)):
    zero(expression, "printed ABC family in original form factor " + str(i))
assert rank(function_equations(abc_printed), [A, B, C]) == 3
print("PASS: all nine printed A,B,C formulas match the restricted general family and preserve all four original form factors.")

five_printed = [rhs(GAUGE, "gauge:n2-five-M-shifts", lhs) for lhs in direct_lhs]
five_printed += [rhs(GAUGE, "gauge:n2-five-crossed-shifts", lhs) for lhs in cross_lhs]
for i, expression in enumerate(original_four(five_printed)):
    zero(expression, "printed n=2 five-parameter family in original form factor " + str(i))
assert rank(function_equations(five_printed), [alpha, beta, gamma, eta, zeta]) == 5
for printed, expected in [
    (five_printed[3].subs(x, 0), alpha),
    (five_printed[6].subs(x, 0), beta),
    (M**2*sp.diff(five_printed[6], x), gamma),
    (five_printed[5].subs(x, 0), eta),
    (five_printed[8].subs(x, 0), zeta),
]:
    zero(printed-expected, "five-parameter Taylor coordinate")
print("PASS: printed minimal n=2 family has five independent directions, the five stated Taylor coordinates, and zero change in all four original form factors.")
print(f"PASS: {len(parsed)} actual LaTeX right-hand sides read and audited; no numeric mass or kinematic specialization was used.")
