# -*- coding: utf-8 -*-
import make_gp_figures as m
p = m.__file__
s = open(p, encoding='utf-8').read()
R = [("panel(ax, f\"(a) Anchoring to the UPDRS gait item, I² = {ANC['pooled']['I2']:.0f}%\")", "panel(ax, f\"(a) Anchoring, UPDRS gait item (I² = {ANC['pooled']['I2']:.0f}%)\")"),
     ('"(c) ON/OFF SRM (bootstrap 95% CI)"', '"(c) ON/OFF SRM (95% CI)"')]
for a, b in R:
    assert a in s, a[:40]
    s = s.replace(a, b)
open(p, 'w', encoding='utf-8').write(s)
print('patched')
