# STOP (iteration 2)

iter1 already classifies all 6 cases correctly (report_iter1.md: case 0 -> B, cases 1-5 -> Normal, balanced accuracy 1.00).
The cage-frequency (FTF) branch is physically motivated (a defective roller reaches the load zone once per cage revolution),
takes every frequency from t2w_base.fault_orders(), and its threshold has a stated noise argument (healthy max 1.3 vs 4.0 threshold, B case 6.5).

I found no further change with a physical explanation that the data support:
- No IR or OR examples exist, so any retuning of IR/OR paths would be unfounded; v1 behaviour for them is preserved by construction.
- Lowering the threshold, adding a 2xFTF harmonic or including the 1-3 kHz band would be tuned on 1 fault case, with no physical argument
  beyond what is already in iter1 (the 1-3 kHz band showed structural/1x content in healthy windows, so it is rightly excluded).
- Any more changes would be fitting to 6 cases, which the rules forbid.

Known limitation (unchanged, documented in iter1): v1's 600 Hz grid cannot represent 3xBPFI above ~1500 rpm; it is a property of the base network, not
something these cases can justify changing.
