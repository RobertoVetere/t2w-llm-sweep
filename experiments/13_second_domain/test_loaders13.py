"""Exp. 13: prueba de los cargadores de LIMAN-C y WEG (formas, huecos y recuentos; ni espectros ni puntuaciones)."""
import numpy as np, data13 as D
L = D.liman(); print("LIMAN-C", L["X"].shape, L["X"].dtype, "NaN:", int(np.isnan(L["X"]).sum()), "huecos reparados:", int(L["gaps"].sum()))
for y in sorted(set(L["y"].tolist())):
    print("  clase", y, {int(l): int(((L["y"] == y) & (L["load"] == l)).sum()) for l in sorted(set(L["load"].tolist()))})
W = D.weg(); print("WEG", W["X"].shape, W["X"].dtype, "NaN:", int(np.isnan(W["X"]).sum()))
for l in (0, 50, 75):
    print("  carga", l, {int(dp): int(((W["load"] == l) & (W["depth"] == dp)).sum()) for dp in range(11)})
