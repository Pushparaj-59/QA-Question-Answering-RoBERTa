"""python tests/run_checks.py : parity, unseen inputs, invalid inputs, CPU timing."""
import io, json, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app, engine

T = Path(__file__).parent
ok = True
print("== PARITY (notebook vs app, 3 d.p.) ==")
for r in json.loads((T / "parity_reference.json").read_text()):
    a = engine.answer(r["question"], r["document"])
    same = (a["answer"] == r["answer"] and round(a["confidence"], 3) == round(r["confidence"], 3)
            and round(a["score_diff"], 3) == round(r["score_diff"], 3))
    ok &= same
    print("PASS" if same else "FAIL", "|", r["question"][:40], "| nb", r["answer"], r["confidence"], "| app", a["answer"], a["confidence"])
print("== UNSEEN ==")
for r in json.loads((T / "unseen.json").read_text()):
    a = engine.answer(r["question"], r["document"])
    print(r["question"], "->", a["answer"] or "NO ANSWER", a["confidence"])
print("== INVALID ==")
c = app.test_client()
cases = {"empty text": {"question": "Who?", "document": ""}, "empty question": {"question": "", "document": "Some text."},
         "wrong file type": {"question": "Who?", "document": "x", "file": (io.BytesIO(b"%PDF"), "a.pdf")}}
for name, data in cases.items():
    resp = c.post("/", data=data, content_type="multipart/form-data")
    print(name, "->", resp.status_code, "message shown" if b'class="err"' in resp.data else "NO MESSAGE")
print("== TIMING (CPU, mean of 10 after warm-up) ==")
q, d = "What is a part of Artificial Intelligence?", "Artificial Intelligence is a branch of computer science. Machine learning is a part of Artificial Intelligence."
engine.answer(q, d)
t = [engine.answer(q, d)["seconds"] for _ in range(10)]
print(f"mean {statistics.mean(t):.3f}s  min {min(t):.3f}s  max {max(t):.3f}s")
sys.exit(0 if ok else 1)
