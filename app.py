import logging, os
from flask import Flask, jsonify, render_template, request
from inference import QAEngine

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1_000_000  # 1 MB upload cap
engine = QAEngine(os.environ.get("MODEL_DIR", "model"))


def run(question, document, file):
    """Returns (result, error). Never raises."""
    try:
        if file and file.filename:
            if not file.filename.lower().endswith(".txt"):
                return None, "Wrong file type: please upload a plain .txt file."
            try:
                document = file.read().decode("utf-8")
            except UnicodeDecodeError:
                return None, "That file is not valid UTF-8 text."
        return engine.answer(question, document), None
    except ValueError as exc:
        return None, str(exc)
    except Exception:
        logging.exception("inference failed")
        return None, "Something went wrong while answering. Please try again."


@app.route("/", methods=["GET", "POST"])
def index():
    page = {"question": "", "document": "", "result": None, "error": None}
    if request.method == "POST":
        page["question"] = request.form.get("question", "")
        page["document"] = request.form.get("document", "")
        r, page["error"] = run(page["question"], page["document"], request.files.get("file"))
        if r:
            if r["no_answer"]:
                page["result"] = r
            else:  # show the answer highlighted, with a little surrounding text
                ctx, s, e = r["context"], r["start"], r["end"]
                r.update(before=("…" if s > 400 else "") + ctx[max(0, s - 400):s], hit=ctx[s:e],
                         after=ctx[e:e + 400] + ("…" if len(ctx) > e + 400 else ""))
                page["result"] = r
            page["document"] = r["context"]
    return render_template("index.html", **page)


@app.route("/api/answer", methods=["POST"])
def api():
    d = request.get_json(silent=True) or {}
    r, err = run(d.get("question", ""), d.get("document", ""), None)
    if err:
        return jsonify(error=err), 400
    r.pop("context")
    return jsonify(r)


@app.errorhandler(413)
def too_big(_):
    return render_template("index.html", question="", document="", result=None,
                           error="That file is too large (limit 1 MB)."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
