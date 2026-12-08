import sys; sys.path.insert(0,'/tmp/wsp16/C1_s161')
import numpy as np, torch
from iter1 import Net, slot_bins, class_lines
from t2w_base import HandNet, FGRID
d=np.load('/tmp/wsp16/C1_s161/cases.npz')
for i in range(6):
    x=torch.tensor(d['X'][i]).view(1,1,-1)
    with torch.no_grad():
        o=Net(d['rpm'][i])(x)[0].numpy(); o1=HandNet(d['rpm'][i])(x)[0].numpy()
    print(i,d['y'][i],o.round(2),o.argmax(),'| v1',o1.round(2))
for r in (1730,1750,1772,1797):
    fr=r/60
    for n,cl in class_lines().items():
        print(r,n,[list(FGRID[slot_bins(s,fr,n!='B')]) for s,_ in cl['slots']])
