# LABR Sentiment Analysis with a BiLSTM

Re-implementation of the BiLSTM from *Benchmarking LightGBM and BiLSTM for Sentiment Analysis on
Indonesian E-Commerce Reviews* (arXiv:2605.01322) on **LABR**, a dataset of Arabic book reviews.
Task: 3-class sentiment (Negative 1–2 stars, Neutral 3 stars, Positive 4–5 stars).

**Dataset:** https://www.kaggle.com/datasets/ahmedashrafahmed/labr-dataset
The fixed train / validation / test splits we use are in `data/splits/`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

The NLTK Arabic stopword list ships in `data/nltk_data/`, so nothing else is downloaded.

## Run

| What | Command |
|---|---|
| Tests (14 checks on the pipeline) | `pytest -q` |
| Baselines on validation (majority, TF-IDF + LR, MLP) | `python baselines/run_baselines.py` |
| Paper model, first implementation (R0) | `python -m src.train --name R0_paper --no-packing --no-keep-negations --vocab-size 10000 --patience 0` |
| Paper model, corrected (E3) | `python -m src.train --name E3_paper_fixed --vocab-size 10000 --patience 0` |
| Improved model (S4) | `python -m src.train --name S4 --mode norm --subword 8000 --max-len 150 --pooling mean_max --patience 0` |
| Improved model (C2) | `python -m src.train --name C2 --mode custom --vocab-size 10000 --pooling mean_max --max-len 200 --patience 0` |
| Test set, once at the end | `python -m src.evaluate_test` and `python baselines/run_baselines.py --test` |
| Demo (bonus) | `pip install gradio` then `python app.py` |

Add `--seed 1` / `--seed 2` for the other seeds. Every run writes `runs/<name>_s<seed>/`
(best checkpoint by validation macro-F1, history, metrics, curves) and a row in `results/experiments.csv`.
`python -m src.train --help` lists every option; each fix or improvement is one switch, so it can be
turned on and off and compared.

A GPU is recommended (one run is 2–10 minutes on a Kaggle T4). To run a batch on Kaggle from the command
line: `python kaggle/push.py push final_a`, then `status final_a` and `pull final_a`
(needs the Kaggle CLI and a token).

## Project layout

| Path | Contents |
|---|---|
| `src/text.py` | Arabic cleaning, stopwords (negations kept), normalization, ISRI stemming |
| `src/subword.py` | SentencePiece sub-words, trained on the training set only |
| `src/data.py` | Splits (duplicates and leakage removed), vocabulary, dataset, padding |
| `src/model.py` | The BiLSTM (paper architecture + switches: packing, pooling, pretrained embeddings) |
| `src/train.py` | Training with validation-only model selection |
| `src/evaluate_test.py` | One-time test evaluation, confusion matrices, mean ± std over seeds |
| `baselines/` | Majority, TF-IDF + Logistic Regression, MLP |
| `tests/` | pytest checks (negations kept, no leakage, packing makes output independent of padding …) |
| `results/` | Result tables (validation rounds, final test results) |
| `notebook/`, `src/process_data.py`, `src/models.py` | The team's first implementation |
| `deliverables/` | Report, slides, figures and the scripts that build them |

## Results (test set, mean of 3 seeds)

See `results/test_summary.csv` and the report in `deliverables/report/`.
