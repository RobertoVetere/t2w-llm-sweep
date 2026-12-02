# STOP (iteration 2)

iter1 already classifies all 6 cases correctly. I re-ran it: the ball window gives logits N/IR/B/OR = 3.00/0.93/5.36/3.01
(B wins by 2.35), and the 5 healthy windows keep Normal = 3.00 against <= 0.40 for every fault logit.
`report_iter1.md` shows the same result (balanced accuracy 1.00).

No remaining error exists to explain, so any further change would have no physical justification:
- Re-tuning C0 (1 decade) or VETO (2) would mean fitting them to a single ball window.
  That is the search on these cases the rules forbid, and it adds no physical content.
- The healthy windows have a concentration of about 0.3 decades and the ball window about 2.3.
  C0 = 1 sits in that gap, but one example cannot narrow it further.
- There are no IR or OR examples, so changes to the race paths cannot be checked and would be speculation.
  The VETO term already keeps v1 behaviour for clear race lines.

Open risks to resolve once new errors arrive, not by guessing now:
- A healthy machine with a strong structural resonance could trigger the ball bonus.
- A race fault with weak envelope lines could be read as ball.
Both need new labelled windows (healthy windows from other machines, and IR/OR windows) to be addressed with a physical argument.

The deliverable is therefore iter1.py, unchanged. No iter2.py is written.
