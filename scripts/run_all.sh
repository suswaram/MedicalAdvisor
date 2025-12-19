#!/usr/bin/env bash
set -euo pipefail

/workspace/.venv/bin/python scripts/download_openfda_labels.py --drugs metformin ibuprofen warfarin acetaminophen amoxicillin
/workspace/.venv/bin/python scripts/build_vectorstore.py --reset

echo "Now run: /workspace/.venv/bin/streamlit run app.py"
