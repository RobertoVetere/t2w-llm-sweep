# STOP (iteration 2)

iter1 classifies all 6 cases correctly (BRB +0.69, healthy BRB logits -0.78..-2.40, SE -0.96..-2.0).
No remaining error needs a physical fix, and I found no change that I can justify physically.

I checked the 2sf sidebands (about 4.5-5.5 Hz from 60 Hz, 2 s f ~ 5 Hz) in all 6 windows. The lines are -39..-47 dB
for the BRB case and -38..-51 dB for healthy cases. Healthy cases 2 and 3 have lines at -38..-42 dB, as strong as the
BRB lines. The cause is not in these 6 windows: it could be load or alternator torque ripple, or the amplitude spectrum
from one phase. The BRB case is separated from the healthy ones mainly by the lower-line / upper-line pairing
(min(L, U+12)), which already works. Moving BRB_THR_DB or the upper allowance to widen the 4 dB margin would be a
choice fitted to one BRB window and would risk false BRB or missed BRB on other motors. With one BRB example,
any such change would be tuning to the cases, not a physical argument. The network is left as iter1.
