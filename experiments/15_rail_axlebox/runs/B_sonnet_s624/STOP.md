# STOP (iteration 2)

iter1 already classifies all 6 cases correctly (report_iter1.md: balanced accuracy 1.00). Its cage-line score is 7.1 for the
roller fault and 1.6-2.3 for the 5 healthy boxes, so the margin against the S0 = 5 threshold is large on both sides.

I found no further change with a physical explanation that these data can support:

- The remaining unexplained feature in case 0 is the 6.15x line (9.7x median) near BPFO, seen in the 6-10 kHz band. iter1
  already gives OR a logit of 0.16 on that case, so it causes no error. Using it would mean tuning against a single positive
  example, with nothing to say whether it reflects a physical mechanism (roller hits on the outer race) or something specific
  to this box. There are no OR examples to check it against.
- Moving S0 or GAIN, or adding more cage harmonics, would be fitting to one positive case. That is not physically justified.
- IR and OR are unchanged from v1. There is no IR or OR evidence in these cases, so any edit there would be a guess.
- I ran iter1 at 200, 500 and 2000 rpm to check that it builds and runs. Only the true speed (500 rpm) gives the cage score of
  7.1 on case 0. A wrong speed puts the search windows on the wrong frequencies, as expected.

Open caveats, already listed in REASONING_iter1.md: at 200 rpm only about 5 cage cycles fit in 4 s, and the threshold rests on
one positive example. More depot cases (especially IR/OR and other speeds) are needed before changing anything further.
