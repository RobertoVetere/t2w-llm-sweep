#!/usr/bin/env bash
# Downloads every public dataset used in the experiments into ./data (or $T2W_DATA).
# Each block is skipped if its data is already there, so the script can be re-run after an interruption.
# Requirements: bash, curl, wget, git, unzip, python3 with py7zr (see requirements.txt). Total: about 25 GB.
#
#   bash scripts/get_data.sh            # everything
#   T2W_ONLY="cwru haust" bash scripts/get_data.sh   # only some blocks (names below)
set -euo pipefail
DATA="${T2W_DATA:-$(cd "$(dirname "$0")/.." && pwd)/data}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$DATA" && cd "$DATA"

want() { [ -z "${T2W_ONLY:-}" ] || [[ " $T2W_ONLY " == *" $1 "* ]]; }
# Download $1 to $2 unless $2 already exists. A failed file is reported and skipped, so one blocked host does not stop the rest.
# Mendeley Data sometimes answers scripted downloads with a bot check (HTTP 403): then download that file in a browser
# from the dataset page and put it at the path printed here.
fetch() {
  [ -s "$2" ] && return 0
  mkdir -p "$(dirname "$2")"
  if curl -sSL --fail --retry 5 --retry-delay 15 -o "$2.part" "$1"; then mv "$2.part" "$2"
  else rm -f "$2.part"; echo "FAILED: $2  <-  $1" | tee -a "$DATA/FAILED.txt" >&2; fi
}
# "name<TAB>url" for every file of a Mendeley Data or Zenodo record
mendeley_files() { curl -sSL --retry 5 "https://data.mendeley.com/public-api/datasets/$1" | python3 -c "import json,sys;[print(f['filename']+'\t'+f['content_details']['download_url']) for f in json.load(sys.stdin)['files']]"; }
zenodo_files() { curl -sSL --retry 5 "https://zenodo.org/api/records/$1" | python3 -c "import json,sys;[print(f['key']+'\t'+f['links']['self']) for f in json.load(sys.stdin)['files']]"; }

# --- Bearings: development machine (experiments 01-12) -------------------------------------------------------------
# cwru: CWRU Bearing Data Center (NumPy copy): drive end at 48 kHz + healthy, and the 12 kHz recordings at 1772/1797 rpm
# (clean test of experiment 04 onwards)
if want cwru && [ ! -d CWRU_Bearing_NumPy ]; then
  git clone --depth 1 --filter=blob:none --no-checkout https://github.com/srigas/CWRU_Bearing_NumPy.git
  (cd CWRU_Bearing_NumPy && git ls-tree -r --name-only HEAD | grep -E 'DE48|Normal|/17(72|97)_.*DE12' > /tmp/t2w_sel.txt \
     && git checkout HEAD --pathspec-from-file=/tmp/t2w_sel.txt)
fi

# --- Other tasks of experiment 02 -----------------------------------------------------------------------------------
if want har && [ ! -d HumanActivityRecognition ]; then           # UCI HAR (561 features, official splits)
  git clone --depth 1 --filter=blob:none --no-checkout https://github.com/juandapradam12/HumanActivityRecognition.git
  (cd HumanActivityRecognition && git checkout HEAD -- X_train.txt X_test.txt y_train.txt y_test.txt \
     subject_train.txt subject_test.txt features.txt activity_labels.txt)
fi
if want fsdd && [ ! -d free-spoken-digit-dataset ]; then          # Free Spoken Digit Dataset
  git clone --depth 1 https://github.com/Jakobovski/free-spoken-digit-dataset.git
fi

# --- Bearings: new machines (experiments 05-12, 15) -----------------------------------------------------------------
if want vit; then          # VIT SpectraQuest (Zenodo 20483719): pilot of experiment 05
  zenodo_files 20483719 | while IFS=$'\t' read -r n u; do
    if [[ "$n" == *_0gms.mat ]] && [[ "${n%%_*}" =~ ^(HB|IRF|ORF|BF)$ ]]; then fetch "$u" "VIT-SpectraQuest/$n"; fi; done
fi
if want haust; then        # HAUST-LDV (Mendeley 3d5kcz83ny): T2
  mendeley_files 3d5kcz83ny | while IFS=$'\t' read -r n u; do fetch "$u" "HAUST-LDV/$n"; done
fi
if want aalen; then        # HS Aalen SKF 6314 (Mendeley jr979k6j4k): T3. The 51.2 kHz archive is split in three parts.
  if [ ! -f AALEN/6314_51k.zip ]; then
    mendeley_files jr979k6j4k | while IFS=$'\t' read -r n u; do if [ "$n" = 6314.zip ]; then fetch "$u" "AALEN/$n"; fi; done
    (cd AALEN && unzip -o -q 6314.zip "Type-6314/51,2kHz.zip.*" \
       && cat "Type-6314/51,2kHz.zip.001" "Type-6314/51,2kHz.zip.002" "Type-6314/51,2kHz.zip.003" > 6314_51k.zip \
       && rm -rf Type-6314 6314.zip)
  fi
fi
if want wust; then         # WUST cylindrical roller bearings (Mendeley h7mwygbj5c): T4
  mendeley_files h7mwygbj5c | while IFS=$'\t' read -r n u; do fetch "$u" "CRB/data.zip"; done
fi
if want sutstel; then      # SUT-STEL (Zenodo 24643131): T5
  fetch "https://zenodo.org/records/24643131/files/sut-stel.zip?download=1" SUTSTEL/sut.zip
fi
if want mcc5 && [ ! -d "MCC5/MCC5-THU Motor" ]; then
  # MCC5-THU Motor (Mendeley 6s3dggj9mw, ~9 GB 7z): T6 of experiments 08-12 (bearing and healthy recordings at 1000 and
  # 2000 rpm) and the development motor of experiment 13 (all recordings at 40 Nm). Only those files are extracted.
  mendeley_files 6s3dggj9mw | while IFS=$'\t' read -r n u; do fetch "$u" MCC5/mcc5.7z; done
  (cd MCC5 && python3 - <<'PY'
import re, py7zr
with py7zr.SevenZipFile("mcc5.7z") as z:
    sel = [n for n in z.getnames() if "torque_circulation" in n and n.endswith(".csv") and "/._" not in n
           and (re.search(r"_(1000|2000)rpm", n) or "_40Nm_" in n)]
with py7zr.SevenZipFile("mcc5.7z") as z:
    z.extract(path=".", targets=sel)
print("MCC5:", len(sel), "recordings extracted")
PY
  ) && rm -f MCC5/mcc5.7z
fi

# --- Experiment 13: motor current -----------------------------------------------------------------------------------
if want liman; then        # LIMAN-C (Mendeley kccmrf3864)
  mendeley_files kccmrf3864 | while IFS=$'\t' read -r n u; do
    if [[ "$n" == recordings.csv || "$n" == LIMAN-C_current_measurements_v1.zip ]]; then fetch "$u" "LIMANC/$n"; fi; done
fi
if want weg; then          # WEG 1 hp motor, drilled rotor bar, direct-on-line start-ups (Zenodo 24042759)
  zenodo_files 24042759 | while IFS=$'\t' read -r n u; do
    if [[ "$n" == record_index.csv || "$n" == drilled_bar_startups.zip ]]; then fetch "$u" "WEGBAR/$n"; fi; done
fi

# --- Experiment 14: ICU alarms ---------------------------------------------------------------------------------------
if want vtac; then         # VTaC v1.0 (PhysioNet): only the alarms the experiment used (experiments/14_icu_alarms/downloaded_events.csv)
  mkdir -p VTAC && cp "$REPO/experiments/14_icu_alarms/downloaded_events.csv" VTAC/
  fetch https://physionet.org/files/vtac/1.0/event_labels.csv VTAC/event_labels.csv
  tail -n +2 VTAC/downloaded_events.csv | while IFS=, read -r split rec ev; do
    for x in hea dat; do echo "https://physionet.org/files/vtac/1.0/waveforms/$rec/$ev.$x"; done; done > VTAC/urls.txt
  wget -q -nc -x -nH --cut-dirs=3 -P VTAC -i VTAC/urls.txt || true
fi
if want holter; then       # Noise Holter Database v1.0.0 (PhysioNet, published 17 Nov 2026)
  wget -q -nc -r -np -nH --cut-dirs=3 -A "*.hea,*.dat" -R "index.html*" -P NOISEHOLTER/noise-holter-database-1.0.0 \
    https://physionet.org/files/noise-holter-database/1.0.0/wfdb_files/ || true
fi

# --- Experiment 15: railway axle-box bearings ------------------------------------------------------------------------
if want citef; then        # CITEF-UPM bearing database (Zenodo 3898942, 5084405 and 8241764)
  for z in 3898942 5084405 8241764; do
    zenodo_files $z | while IFS=$'\t' read -r n u; do if [[ "$n" == *.mat ]]; then fetch "$u" "UPMCITEF/$z/$n"; fi; done
  done
fi

echo "Data in $DATA"
