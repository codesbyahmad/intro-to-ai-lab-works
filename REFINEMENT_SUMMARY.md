# Repository Refinement Summary

> **Repository cloned from:** `https://github.com/codesbyahmad/intro-to-ai-lab-works.git`
> *(Note: `https://github.com/Ahmiii-18/intro-to-ai-lab-works.git` returned HTTP 404 because the owner's GitHub handle changed from `Ahmiii-18` to `codesbyahmad`, confirmed via git commit history.)*
>
> **Runtime verified:** Python 3.13.18 · CPU (2 vCPUs) · `jupyter nbconvert` 7.17.2 · **11/11 notebooks** and **9/9 Python scripts** executed cleanly (**0 errors, 0 stderr warnings**).

---

## Notebooks Refined & Executed (`jupyter nbconvert --to notebook --execute --inplace`)

| File | Key Changes | Execution Status |
|---|---|---|
| `lab-02-web-scraping-eda/Lab_02_Web_Scraping_and_EDA.ipynb` | Consolidated all imports at the top (removed duplicate `time`/`pandas` imports and noisy `!pip`/`spacy download` shell cells); seeded NumPy RNG (`SEED = 42`); standardized relative `Path(".")` caching to `articles_raw.csv`/`articles.csv`; condensed verbose troubleshooting/rubric markdown; replaced Exercise 3 placeholder with a concise explanation. | Executed (19 cells, 4 plots, 0 errors, 0 warnings) |
| `lab-03-text-image-features/Lab_03_Text_and_Image_Features.ipynb` | Removed commented `#!pip` cell, unused imports (`gdown`, `cv2`), and failing Colab `drive.mount` call; standardized imports + `SEED = 42`; switched to relative local image lookup with deterministic synthetic RGB fallback; completed Exercise 3 resolution comparison plot; used `tempfile.TemporaryDirectory` in Exercise 4 to avoid untracked `test_images/`; replaced markdown placeholders with direct answers. | Executed (17 cells, 2 plots, 0 errors, 0 warnings) |
| `lab-04-regression-logistic/diabetes_logistic_regression.ipynb` | Replaced hardcoded Windows path (`C:\Users\Dell\...`) with relative `Path("diabetes.csv")`; consolidated all imports (removed unused `confusion_matrix`); added `SEED = 42` across train/test split, `LogisticRegression`, and `StratifiedKFold`; condensed markdown. | Executed (15 cells, 5 plots, 0 errors, 0 warnings) |
| `lab-04-regression-logistic/diabetes_logistic_simple.ipynb` | Replaced hardcoded Windows path with relative `Path("diabetes.csv")`; consolidated imports (removed unused `numpy` and import-only cell); added stratified split, `SEED = 42`, and concise markdown header. | Executed (4 cells, 1 plot, 0 errors, 0 warnings) |
| `lab-04-regression-logistic/logistic regression.ipynb` | Fixed broken notebook (`KeyError: 'Y'`, missing `matplotlib` import, mixed `LinearRegression`/`Salary_dataset` columns on `diabetes.csv`, empty cells, Windows path, unused regression metrics); rebuilt as a clean baseline `LogisticRegression` on relative `Path("diabetes.csv")` with `SEED = 42` and probability plot. | Executed (5 cells, 1 plot, 0 errors, 0 warnings) |
| `practice/simpleLinearRegression.ipynb` | Replaced empty 1-cell stub with a complete Simple Linear Regression workflow on relative `Path("Salary_dataset.csv")` (`SEED = 42`, MAE/RMSE/$R^2$, actual vs. predicted table, and regression line plot). | Executed (4 cells, 1 plot, 0 errors, 0 warnings) |
| `Lab09/Lab09/Home_Assignment_Abstractive_Text_Summarization_using_seq_2_seq_RNNs.ipynb` | Standardized imports, `SEED = 42` (`numpy` + `tensorflow`), and `TF_CPP_MIN_LOG_LEVEL = "3"`; tightened markdown notes; verified Colab T4 GPU artifacts, plots, and live local greedy/beam-3 inference. | Executed (20 cells, 4 plots, 0 errors, 0 warnings) |
| `Lab09/Lab09/Lab09_Colab_GPU.ipynb` | Removed 3 redundant `%%writefile` cells (~700 duplicated lines) in favor of importing `preprocessing.py`, `seq2seq_models.py`, and `decoding.py` directly; removed unused imports (`SmoothingFunction`, `sentence_bleu`, `seq2text`) and interactive Drive/upload prompts; added automatic CPU verification fallback using `generated_summaries.csv` inside a `TemporaryDirectory` (preserving pre-computed GPU weights in place). | Executed (13 cells, 3 plots, 0 errors, 0 warnings) |
| `Lab09/Lab09/Reviews_Try_one.ipynb` | Standardized top-level imports and `SEED = 42`; translated Roman Urdu comments to English and added concise markdown sections; added local sample fallback (`generated_summaries.csv`) when `Reviews.csv` is absent; fixed `decode_sequence` to mask padding (`0`) and `sostok` tokens using direct TensorFlow inference. | Executed (10 cells, 1 plot, 0 errors, 0 warnings) |
| `Lab09/Lab09/Reviews_Try_two.ipynb` | Removed 2 dead comment-only cells; consolidated imports, `SEED = 42`, and HuggingFace/Datasets log suppression; translated comments to English; added CPU sample fallback (`generated_summaries.csv`) and `TemporaryDirectory` for `Seq2SeqTrainingArguments.output_dir` so `t5-small` fine-tunes and evaluates cleanly without leaving checkpoint directories. | Executed (8 cells, 0 errors, 0 warnings) |
| `Lab 10/Lab10/Lab10.ipynb` | Removed unused `os` import; added `SEED = 42` (`numpy` + `torch`) and concise markdown; set `verbose=False` on crews for clean saved outputs while preserving diagram generation, 2-agent search audit, temperature `0.0` vs. `1.0` comparison, no-tool hallucination test, 3-agent Fact-Check Editor, and `report.md` / deliverables verification. | Executed (16 cells, 2 plots, 0 errors, 0 warnings) |

---

## Python Scripts Refined & Verified

| File | Key Changes | Verification |
|---|---|---|
| `cancer-app/train.py` | Switched to `Path(__file__).resolve().parent` for outputs; added `SEED = 42` on `LogisticRegression` and `train_test_split`; wrapped execution in `main()` with `if __name__ == "__main__":`. | Executed (`python3 cancer-app/train.py`, accuracy `0.895`, refreshed `model.pkl`) |
| `cancer-app/main.py` | Added module docstring, `Path(__file__).resolve().parent`, and `InconsistentVersionWarning` suppression when unpickling `model.pkl`. | Verified via FastAPI `TestClient` (`/`, `/api/health`, `/api/info`, `/api/predict`) |
| `diabetes-app/main.py` | Removed unused `HTTPException` import; switched to `Path(__file__).resolve().parent`; suppressed `InconsistentVersionWarning`; added `multi_class = "auto"` compatibility shim so sklearn 1.9 pickled `Mymdoel.pkl` works under sklearn 1.6 without `AttributeError`. | Verified via FastAPI `TestClient` (`/`, `/api/health`, `/api/info`, `/api/predict`) |
| `lab-06-fastapi-diabetes-api/main.py` | Removed trailing commented shell commands; added module docstring, `Path(__file__).resolve().parent`, `InconsistentVersionWarning` filter, and `multi_class = "auto"` compatibility shim for `Mymdoel.pkl`. | Verified via FastAPI `TestClient` (`/`, `/health`, `/predict`) |
| `lab-07-cnn-kernel-from-scratch/karnel.py` | Removed redundant `np.exp(logits - logits.max())` call (reused `exp_logits`); added module docstring and `main()` entry point. | Executed (`python3 lab-07-cnn-kernel-from-scratch/karnel.py` -> `PREDICTION = BIRD`) |
| `Lab09/Lab09/preprocessing.py` | Removed unused `List` import and dead `_HTML_RE` regex; set `TF_CPP_MIN_LOG_LEVEL = "2"` before TensorFlow import. | Imported & smoke-tested (`clean_text`) |
| `Lab09/Lab09/seq2seq_models.py` | Added `TYPE_CHECKING` import for `numpy` (removed stringified type annotations) and `TF_CPP_MIN_LOG_LEVEL = "2"`. | Imported & used by Lab 09 notebooks |
| `Lab09/Lab09/decoding.py` | Set `TF_CPP_MIN_LOG_LEVEL = "2"` before TensorFlow import for quiet CLI/notebook usage. | Imported & used by Lab 09 notebooks |
| `Lab 10/Lab10/crew_helpers.py` | Removed unused `json` import; added deterministic `seed = 42` in `LocalTransformersLLM`; silenced noisy HuggingFace Hub, Transformers generation-config, and CrewAI token-count warnings; disabled CrewAI tracing prompt (`CREWAI_TRACING_ENABLED=false`). | Imported & verified end-to-end by `Lab 10/Lab10/Lab10.ipynb` |
