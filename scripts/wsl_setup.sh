set -e
export DEBIAN_FRONTEND=noninteractive
echo "== apt =="
apt-get update -qq
apt-get install -y -qq python3-pip python3-venv python3-dev build-essential libsndfile1 >/dev/null
echo "== venv =="
python3 -m venv /opt/cs-venv
/opt/cs-venv/bin/python -m pip install -q --upgrade pip
echo "== torch cpu =="
/opt/cs-venv/bin/pip install -q "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu
echo "== stack =="
/opt/cs-venv/bin/pip install -q \
  "transformers==5.24.0" "faster-whisper==1.2.1" "librosa==1.0.1" \
  "soundfile==0.14.0" "yfinance==1.8.0" "statsmodels==0.15.0" \
  numpy pandas scipy matplotlib typer rich python-dotenv pytest
echo "== verify =="
/opt/cs-venv/bin/python - <<'PY'
mods = ["numpy","pandas","scipy","torch","transformers","librosa","soundfile",
        "faster_whisper","ctranslate2","yfinance","statsmodels","matplotlib","av"]
for m in mods:
    try:
        mod = __import__(m)
        print(f"  {m:16} {getattr(mod,'__version__','?')}")
    except Exception as e:
        print(f"  {m:16} FAIL {type(e).__name__}: {e}")
PY
echo "== DONE =="
