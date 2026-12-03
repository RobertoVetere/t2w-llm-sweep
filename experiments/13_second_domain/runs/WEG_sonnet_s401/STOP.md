# STOP (iteration 2)

iter1.py already classifies all 6 cases correctly (report_iter1.md: balanced accuracy 1.00; check_iter1.json: accepted).
Expected logits are: BRB window +0.79 for BRB, and Healthy for the 5 healthy windows (BRB logits -0.11 to -1.51, SE < -1.1).

The remaining weakness is the small BRB margin: the BRB window is about 5 dB above the best healthy window, and the
healthy cases 2 and 5 sit only about 0.1 logit (0.7 dB) below the threshold. I found no physical argument that moves
the threshold or gate further.

- A second constant would have to be placed between the 6 windows' values. That is a threshold chosen to fit
  one BRB example, not one derived from the machine. It would also cost sensitivity on the other motors the
  network is used on.
- The lines at +-2.38 Hz (0.04 f1) around the fundamental (about -30 dB) appear in the BRB window and in all 5 healthy ones. They do
  not separate the classes, so they give no physical lever.
- A single confirmed-bar example is not enough to justify tightening or loosening the BRB threshold, the
  floor gate, or the sideband-symmetry rule beyond the formulas already in iter1.py.

Changing iter1 further would be tuning on 6 windows. I therefore leave iter1.py as the current network and add no iter2.py.
