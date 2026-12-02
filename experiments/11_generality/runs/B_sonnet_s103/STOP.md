# STOP (iteration 2)

iter1 classifies all 6 cases correctly (report_iter1.md: balanced accuracy 1.00; I re-ran it: ball window B=4.20 vs Normal 3.00 and OR 1.98; healthy windows B<=0.78, all Normal).
There is no remaining error to explain, so any further change would be unmotivated by the data.

Changing anything now would be either:
- tuning on cases that are already right (the B gain 2.0 and the FTF term in iter1 already rest on a single window, so they are weakly supported; the margin of about 1.2 logits on the ball window and about 2.2 on healthy windows is the only evidence), or
- guessing at IR/OR behaviour, for which there are no examples. v1's IR and OR templates and gains are intact in iter1 and should be preserved.

Open risk, for when a new error arrives: the B gain and the FTF term come from one ball window. Test them on more ball faults and on other machines, where low-frequency drift near FTF could raise false alarms.
