# Question answering over your own document (SQuAD 2.0, RoBERTa)
Paste a document, ask a question; the app highlights the answer or says it is not there.

## Run (CPU, offline once the model is in `model/`)
```bash
git clone <YOUR_REPO_URL> && cd qa-app
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# download model.zip (link: <WEIGHTS_URL>) and unzip into ./model
python app.py                                           # open http://127.0.0.1:5000
python tests/run_checks.py                              # parity, unseen, invalid, timing
```
Weights are not in git (too large); see the link above. Colab export: run `export_model.py` after training.
