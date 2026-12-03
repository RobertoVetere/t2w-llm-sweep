s = open('synth_check.py').read()
s = s.replace("fc=4500.0, amp=6e-2, tau=8e-5", "fc=4500.0, amp=1.0, tau=8e-5")
open('synth_check.py', 'w').write(s)
print('patched')
