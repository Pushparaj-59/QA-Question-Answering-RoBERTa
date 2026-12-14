# Run in a Colab cell AFTER training (needs `model`, `tokenizer`; clone the repo first so inference.py is importable).
import json, os, shutil
from inference import QAEngine

OUT = "model"
cfg = {"base_model": "roberta-base", "max_length": 384, "stride": 128,
       "max_answer_tokens": 30, "threshold": 0.0,  # tune on validation data, then write the value here
       "seed": 42, "trained_on": "SQuAD 2.0 train split (state your exact subset)"}
model.save_pretrained(OUT, safe_serialization=True)   # weights + config.json
tokenizer.save_pretrained(OUT)                        # vocab, merges, tokenizer.json, special tokens
json.dump(cfg, open(f"{OUT}/app_config.json", "w"), indent=2)

PARITY = [  # three fixed inputs, reused by tests/run_checks.py
 ("When did Marie Curie win the Nobel Prize in Chemistry?", "Marie Curie won the Nobel Prize in Physics in 1903 and the Nobel Prize in Chemistry in 1911."),
 ("What is a part of Artificial Intelligence?", "Artificial Intelligence is a branch of computer science. Machine learning is a part of Artificial Intelligence."),
 ("Who painted the Mona Lisa?", "The Louvre is the world's most-visited museum and is located in Paris."),
]
nb = QAEngine(model=model, tokenizer=tokenizer, config=cfg)   # notebook-side reference (CPU, fp32)
ref = []
for q, c in PARITY:
    r = nb.answer(q, c)
    ref.append({"question": q, "document": c, **{k: r[k] for k in ("answer", "confidence", "score_diff", "no_answer")}})
os.makedirs("tests", exist_ok=True)
json.dump(ref, open("tests/parity_reference.json", "w"), indent=2)
print(json.dumps(ref, indent=2))
shutil.make_archive("model", "zip", OUT)  # then: from google.colab import files; files.download("model.zip")
