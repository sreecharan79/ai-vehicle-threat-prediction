# Vehicle Network Threat Monitor

An educational Streamlit project that uses a Random Forest classifier to label
**synthetic** vehicle-network telemetry as Normal, Flooding, Spoofing, or Replay.
It does not connect to a vehicle or analyze live traffic.

## Run locally

Python 3.9 or newer is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. The model and sample data are generated
locally at startup; no external dataset is downloaded.

## Test

```powershell
python -m unittest discover -s tests -v
```

## How it works

- `threat_model.py` creates reproducible synthetic samples and trains a
  `RandomForestClassifier` on nine numeric telemetry features.
- `app.py` provides a dashboard, interactive single-sample prediction, model
  feature-importance chart, and a view of generated examples.
- The displayed holdout score is measured using synthetic data from the same
  generator. It should not be interpreted as expected accuracy on real vehicle
  networks.

This prototype is not a safety-certified system, intrusion prevention system,
or replacement for automotive cybersecurity engineering and validation.
