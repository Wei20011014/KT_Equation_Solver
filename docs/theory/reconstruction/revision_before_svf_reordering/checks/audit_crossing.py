from pathlib import Path
import re
from fractions import Fraction

base = Path('output/pdf/dpipi_appendix_c_derivation_source')
text = (base / '03_dispersive_steps.tex').read_text()
# These sign triples combine the channel coefficients in 01_discontinuities
# with the crossing weights of Eq. (5.1.7) in the supplied D1Dpipi.pdf.
# F/G remain internal generator labels for the displayed components A/B.
signs = {
    ('F',0,'t'): ('++-', '++-'), ('F',0,'u'): ('++-', '++-'),
    ('G',0,'t'): ('--+', '--+'), ('G',0,'u'): ('++-', '++-'),
    ('F',1,'t'): ('--+', '++-'), ('F',1,'u'): ('++-', '--+'),
    ('G',1,'t'): ('++-', '--+'), ('G',1,'u'): ('++-', '--+'),
}
count = 0
for block in re.findall(r'\\begin\{align\}(.*?)\\end\{align\}', text, re.S):
    match = re.search(r'\\label\{(insert|rearranged|restore|common)-([FG])([01])(?:-([stu]))?\}', block)
    if not match:
        continue
    stage, F, I, fixed = match.groups()
    I = int(I)
    if stage == 'common':
        channels = ('s','t','u')
    elif stage == 'restore':
        channels = (fixed,)
    else:
        channels = tuple(ch for ch in 'stu' if ch != fixed)
    expected = ''
    expected_orders=[]
    for ch in channels:
        if ch=='s':
            if not (F=='G' and I==0):
                expected += '+'
                expected_orders.append(('s','n-1' if F=='F' and I==1 and stage!='insert' else 'n'))
        else:
            expected += ''.join(signs[F,I,ch])
            expected_orders += [(ch,o) for _ in range(2) for o in (('n','n','n') if stage=='insert' else ('n','n-2','n-1'))]
    actual = ''.join(re.findall(r'^&\\quad([+-])', block, re.M))
    assert actual==expected, (match.group(0), actual, expected)
    actual_orders = re.findall(r"\(([stu])'-\1-i0\)\1'\^\{([^}]+)\}", block)
    assert actual_orders==expected_orders,(match.group(0),actual_orders,expected_orders)
    count += 1
assert count == 40, count
# Independently check the linear/quadratic kernel identities for both n=2,3
# using exact rational arithmetic, including both signs of the quadratic term.
kernel_checks=0
for n in (2,3):
    for x in (Fraction(1,7),Fraction(5,3)):
        for xp in (Fraction(7,2),Fraction(19,4)):
            for a,b,c in ((3,2,0),(3,-3,0),(5,7,-1),(5,-2,1)):
                raw=x**n*(a+b*xp+c*xp*xp)/((xp-x)*xp**n)
                if c==0:
                    rearr=(a+b*x)*x**(n-1)/((xp-x)*xp**(n-1))
                    remainder=-a*x**(n-1)/xp**n
                else:
                    rearr=(a+b*x+c*x*x)*x**(n-2)/((xp-x)*xp**(n-2))
                    remainder=-(a+b*x)*x**(n-2)/xp**(n-1)-a*x**(n-1)/xp**n
                assert raw==rearr+remainder
                kernel_checks+=1
print(f'PASS: all {count} generated channel equations match independent crossing signs and subtraction orders.')
print(f'PASS: {kernel_checks} exact linear/quadratic kernel identities checked.')
