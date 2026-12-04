import numpy as np, torch, sys, math, importlib
sys.path.insert(0,'.'); sys.path.insert(0,'an')
import t2w_base as tb
geom=sys.argv[1]; rpm=float(sys.argv[2]); kind=sys.argv[3]
import synth2 as S  # runs nothing if no args? 
