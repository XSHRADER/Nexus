# NEXUS

[![tests](https://github.com/XSHRADER/Nexus/actions/workflows/tests.yml/badge.svg)](https://github.com/XSHRADER/Nexus/actions/workflows/tests.yml)

A document assistant that runs on your own PC. It searches your files, picks a
local model for each question through [Ollama](https://ollama.com), and shows
which passages the answer came from. Cloud models can be switched on, but are
off by default.

- Hybrid search (vectors and BM25, fused and re-ranked) over PDF, DOCX, TXT and Markdown
- A trained router that picks the task and the model
- A truth check that compares each sentence of an answer with your files
- Blind A/B comparisons of models, and a council mode where a judge merges several answers
- Flashcards and a weekly digest from a watched folder
- Folder clean-up (sort, duplicates, large files) with a preview and undo

## Running it

You need Python 3.11 to 3.13, and Ollama with at least one chat model.

```bash
ollama pull llama3.1:8b
python run.py
```

On Windows you can double-click `start.bat`, which also creates the virtual
environment and installs the dependencies. To do that by hand:

```bash
python -m venv nexus-env
nexus-env\Scripts\activate          # macOS/Linux: source nexus-env/bin/activate
pip install -r requirements.txt
```

`run.py` starts Ollama if needed, indexes new files in `documents/` and opens
the app. The first run downloads two search models of about 90 MB each.

| command | does |
|---|---|
| `python run.py --check` | test the setup with one real question, then exit |
| `python run.py --server` | use the plain HTML page instead of Streamlit |
| `python run.py --rebuild` | index everything again |
| `python run.py --train` | retrain the router |
| `python run.py --test` | run the tests (no Ollama, network or keys needed) |
| `python -m nexus` | chat in the terminal |
| `python -m nexus.ingest` | index new and changed files |

## How an answer is made

```
question -> router -> retrieval -> model chain -> answer -> truth check
```

Every answer goes through `nexus/engine.py`. The router decides the task and
whether your documents are needed. The model choice depends on the task, an
estimate of how hard the question is, what is installed, and what is already
loaded in GPU memory. It returns a list rather than one model, so if the first
one fails the next one answers and the app says so.

Each automatic choice can be overridden under *Answer settings*, and *How this
was answered* shows what was chosen and why.

### Retrieval

```
vector top 40 + BM25 top 40 -> reciprocal rank fusion -> cross-encoder on the top 25 -> top k
```

- Chunks are 240 embedding tokens with an overlap of 48. `all-MiniLM-L6-v2`
  silently cuts input at 256 tokens. The first version used 1,600-character
  chunks, and 34% of the tokens in the demo documents never reached the model.
- The two searches are fused by rank, because cosine similarity and BM25 scores
  are not on the same scale.
- The index stores the settings it was built with and is rebuilt when they change.

## Results

### Retrieval on SciFact

5,183 abstracts and 300 questions from the [BEIR](https://github.com/beir-cellar/beir)
benchmark. Run it with `python -m nexus.evaluate_corpus`.

| configuration | nDCG@10 | recall@10 | MRR | time per question |
|---|---|---|---|---|
| BM25 | 0.628 | 0.746 | 0.597 | 0.03 s |
| vectors | 0.656 | 0.780 | 0.623 | 0.01 s |
| both, fused | 0.691 | 0.806 | 0.664 | 0.05 s |
| fused + cross-encoder | **0.704** | **0.810** | **0.681** | 0.46 s |

95% intervals for the nDCG@10 gains, from a paired bootstrap over the questions:

| step | gain | interval |
|---|---|---|
| vectors to fused | +0.035 | +0.008 to +0.062 |
| fused to fused + cross-encoder | +0.013 | -0.014 to +0.040 |
| vectors to the full pipeline | +0.048 | +0.015 to +0.081 |

The cross-encoder's own gain is within noise, and it costs about 0.4 s a
question. The BEIR paper reports 0.665 for its BM25 baseline, a little better
than the simpler BM25 here. Indexing took 251 s on the CPU.

### Retrieval on the demo documents

18 questions over `documents/`, run with `python -m nexus.evaluate`. *Grounded*
means the retrieved text contains the answer. With only a few thousand words
indexed, one question moves a score by 0.056, so SciFact is the better guide.

| configuration | recall@1 | recall@5 | MRR | grounded@5 |
|---|---|---|---|---|
| BM25 | 0.389 | 0.944 | 0.594 | 0.889 |
| vectors | 0.556 | 1.000 | 0.736 | 0.944 |
| both, fused | 0.556 | 1.000 | 0.769 | 0.944 |
| fused + cross-encoder | 0.778 | 1.000 | 0.861 | 0.889 |

At the default depth of ten passages, the text contains the answer for all 18.

### Router

Accuracy on two sets of prompts that are kept out of training:

| router | 100 prompts | 150 prompts |
|---|---|---|
| keyword rules and nearest examples | 0.900 | 0.893 |
| trained classifier | **1.000** | **0.987** |

The classifier is logistic regression in numpy on hashed n-grams and MiniLM
embeddings. On whether a question needs your documents, it has precision 0.929
and recall 1.000. The training and test prompts have the same origin, so expect
lower accuracy on real questions. Corrections made in the chat are added to the
training data, and a retrained router is only used if it scores at least as
well as the current one.

### Truth check

60 labelled claims, 20 of each kind, checked by `cross-encoder/nli-deberta-v3-small`:

| checker | accuracy, given the passage | accuracy, finding its own | contradictions caught |
|---|---|---|---|
| keyword overlap | 0.533 | 0.467 | 0.150 |
| NLI model | **0.833** | **0.750** | **0.900** |

It makes mistakes in both directions. It can miss support that sits inside a
long passage, and it called 3 of 20 unknowable claims contradicted, so treat
its result as a hint about where to look.

### Is a cloud model worth it?

`llama3.1:8b` and `gpt-oss-120b` answered the same 242 prompts, graded by two
judge models. On the 223 where the judges agreed, the local answer was good
enough 82.5% of the time. Predicting the other 17.5% from the prompt did not
work (AUC 0.61 to 0.63), so NEXUS never switches to the cloud by itself.

## Cloud models

Copy `.env.example` to `.env`, add a key for Gemini, Groq, OpenRouter, Mistral
or DeepSeek, then switch cloud on under *Answer settings*. Gemini, Groq and
OpenRouter have been used with real keys. Mistral and DeepSeek have only been
tested against a mock.

- Questions that use your documents stay local unless *Send documents to cloud* is ticked.
- Folder actions never use the cloud.
- Paid models need *Allow paid models*, and each provider has a daily limit.
- If a provider fails, the next model answers and the app says why.

Model names are in `cloud_models.toml`. To try this without keys, run
`demos/mock_ollama.py` and `demos/mock_cloud.py`.

## Folder actions

Ask it to analyze a folder, find duplicates or large files, sort a folder,
remove empty folders, or undo the last sort. No model is involved. Anything
that moves or deletes files shows a preview and waits for *Apply*. Sorting
never overwrites a file, and drive roots, the home folder and system folders
are refused.

## Local server

`run.py --server` only answers its own page. It checks the `Host` and `Origin`
headers, accepts JSON only, and limits body size. `/api/chat` never changes a
file: it returns a preview with an id, and `/api/apply` runs that one action
once, within 10 minutes.

## Configuration

Nothing has to be configured. To change the defaults, copy `nexus.toml.example`
to `nexus.toml`; each setting is described there. These environment variables
set where things are:

| variable | default |
|---|---|
| `NEXUS_OLLAMA_URL` | `OLLAMA_HOST`, or `http://127.0.0.1:11434` |
| `NEXUS_NUM_CTX` | `8192` (lower it if a model does not fit in GPU memory) |
| `NEXUS_DOCS_DIR` | `documents/` |
| `NEXUS_INDEX_DIR` | `vector_store/` |
| `NEXUS_DATA_DIR` | `data/` |
| `NEXUS_DB` | `data/nexus.db` |
| `NEXUS_MODELS_DIR` | `models/` |
| `NEXUS_CONFIG`, `NEXUS_ENV_FILE` | `nexus.toml`, `.env` |
| `NEXUS_LOG_LEVEL` | `INFO` |

## Layout

| path | contents |
|---|---|
| `nexus/` | the application; start with `engine.py` |
| `app.py`, `app_pages/` | Streamlit pages |
| `train/` | training the router |
| `eval/` | test sets and saved results |
| `tests/`, `demos/` | tests, and the mocks they use |
| `documents/` | files to search, with a few demo notes |

Changes are listed in [CHANGELOG.md](CHANGELOG.md). To release, set the version
in `pyproject.toml` and `nexus/__init__.py`, add a changelog section, and push a
tag such as `v1.6.0` once the tests have passed.

## License

[MIT](LICENSE)
