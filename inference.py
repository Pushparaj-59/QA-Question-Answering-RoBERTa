"""Inference module: sliding-window extractive QA with a no-answer threshold."""
import json, math, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

MAX_CHARS = 300_000


class QAEngine:
    def __init__(self, model_dir="model", model=None, tokenizer=None, config=None):
        if model is None:  # normal path: load the exported artefacts
            d = Path(model_dir)
            config = json.loads((d / "app_config.json").read_text())
            tokenizer = AutoTokenizer.from_pretrained(d)
            model = AutoModelForQuestionAnswering.from_pretrained(d)
        self.cfg, self.tok = config, tokenizer
        self.model = model.to("cpu").float().eval()  # CPU, fp32: same as the laptop

    @torch.no_grad()
    def answer(self, question, context):
        question, context = (question or "").strip(), (context or "").strip()
        if not question:
            raise ValueError("Please type a question.")
        if not context:
            raise ValueError("The document is empty. Paste text or upload a .txt file.")
        if len(context) > MAX_CHARS:
            raise ValueError(f"The document is too long (limit {MAX_CHARS:,} characters).")
        c, t0 = self.cfg, time.perf_counter()
        enc = self.tok(question, context, max_length=c["max_length"], stride=c["stride"],
                       truncation="only_second", return_overflowing_tokens=True,
                       return_offsets_mapping=True, padding=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping")
        enc.pop("overflow_to_sample_mapping")
        out = self.model(**enc)
        best, null = (-1e9, 0, 0), 1e9
        for i in range(offsets.shape[0]):  # one pass per window of the document
            s, e = out.start_logits[i].numpy(), out.end_logits[i].numpy()
            seq = enc.sequence_ids(i)
            null = min(null, float(s[0] + e[0]))  # <s> token = "no answer" score
            for si in np.argsort(s)[-20:]:
                for ei in np.argsort(e)[-20:]:
                    if seq[si] != 1 or seq[ei] != 1 or ei < si or ei - si + 1 > c["max_answer_tokens"]:
                        continue
                    sc = float(s[si] + e[ei])
                    if sc > best[0]:
                        best = (sc, int(offsets[i][si][0]), int(offsets[i][ei][1]))
        diff = best[0] - null
        conf = 1 / (1 + math.exp(-max(-30.0, min(30.0, diff))))
        found = diff >= c["threshold"] and best[0] > -1e8
        return {"answer": context[best[1]:best[2]] if found else None,
                "start": best[1] if found else None, "end": best[2] if found else None,
                "confidence": round(conf, 4), "score_diff": round(diff, 4),
                "no_answer": not found, "windows": int(offsets.shape[0]),
                "seconds": round(time.perf_counter() - t0, 3), "context": context}
