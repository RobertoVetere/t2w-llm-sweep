#!/usr/bin/env bash
# Descarga los datasets públicos usados en los experimentos en ./data (o en $T2W_DATA).
set -euo pipefail
DATA="${T2W_DATA:-$(cd "$(dirname "$0")/.." && pwd)/data}"
mkdir -p "$DATA" && cd "$DATA"

# 1) CWRU Bearing Data Center (copia en NumPy): lado de accionamiento a 48 kHz + sanos,
#    y las grabaciones a 12 kHz de 1772/1797 rpm (prueba limpia del experimento 04)
if [ ! -d CWRU_Bearing_NumPy ]; then
  git clone --depth 1 --filter=blob:none --no-checkout https://github.com/srigas/CWRU_Bearing_NumPy.git
  (cd CWRU_Bearing_NumPy && git ls-tree -r --name-only HEAD | grep -E 'DE48|Normal|/17(72|97)_.*DE12' > /tmp/t2w_sel.txt \
     && git checkout HEAD --pathspec-from-file=/tmp/t2w_sel.txt)
fi

# 2) UCI HAR (561 rasgos, particiones oficiales)
if [ ! -d HumanActivityRecognition ]; then
  git clone --depth 1 --filter=blob:none --no-checkout https://github.com/juandapradam12/HumanActivityRecognition.git
  (cd HumanActivityRecognition && git checkout HEAD -- X_train.txt X_test.txt y_train.txt y_test.txt \
     subject_train.txt subject_test.txt features.txt activity_labels.txt)
fi

# 3) Free Spoken Digit Dataset
[ -d free-spoken-digit-dataset ] || git clone --depth 1 https://github.com/Jakobovski/free-spoken-digit-dataset.git

# 4) Experimentos 05 y 06: VIT SpectraQuest (Zenodo 20483719, piloto) y HAUST-LDV (Mendeley 3d5kcz83ny, prueba limpia)
mkdir -p VIT-SpectraQuest HAUST-LDV
python3 - <<'PY'
import json, urllib.request, os
z = json.load(urllib.request.urlopen("https://zenodo.org/api/records/20483719"))
for f in z["files"]:
    if f["key"].endswith("_0gms.mat") and f["key"].split("_")[0] in ("HB", "IRF", "ORF", "BF") and not os.path.exists("VIT-SpectraQuest/" + f["key"]):
        urllib.request.urlretrieve(f["links"]["self"], "VIT-SpectraQuest/" + f["key"])
m = json.load(urllib.request.urlopen("https://data.mendeley.com/public-api/datasets/3d5kcz83ny"))
for f in m["files"]:
    if not os.path.exists("HAUST-LDV/" + f["filename"]):
        urllib.request.urlretrieve(f["content_details"]["download_url"], "HAUST-LDV/" + f["filename"])
for d in [("jr979k6j4k", "AALEN"), ("h7mwygbj5c", "CRB")]:
    m = json.load(urllib.request.urlopen(f"https://data.mendeley.com/public-api/datasets/{d[0]}"))
    os.makedirs(d[1], exist_ok=True)
    for f in m["files"]:
        out = d[1] + "/" + ("data.zip" if d[1] == "CRB" else f["filename"])
        if not os.path.exists(out):
            urllib.request.urlretrieve(f["content_details"]["download_url"], out)
PY
# HS Aalen: reconstruir el archivo de 51,2 kHz (dividido en tres partes dentro de 6314.zip)
if [ ! -f AALEN/6314_51k.zip ]; then
  (cd AALEN && unzip -o -q 6314.zip "Type-6314/51,2kHz.zip.*" && cat "Type-6314/51,2kHz.zip.001" "Type-6314/51,2kHz.zip.002" "Type-6314/51,2kHz.zip.003" > 6314_51k.zip && rm -rf Type-6314)
fi

# SUT-STEL (Zenodo 24643131, 29 nov 2026): exp. 08
mkdir -p SUTSTEL && [ -f SUTSTEL/sut.zip ] || curl -sL -o SUTSTEL/sut.zip "https://zenodo.org/records/24643131/files/sut-stel.zip?download=1"

echo "Datos en $DATA"
