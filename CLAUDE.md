# FinSight AI

Portfolio project by Tushar, a product manager with credit card and fintech experience (led the Amazon Pay ICICI Bank credit card). The goal is to learn how AI products are built, end to end, and finish by 31 December 2026.

## What we're building
1. A credit card fraud detection model trained on the Kaggle creditcardfraud dataset (data/raw/creditcard.csv).
2. A RAG-based LLM agent over CFPB credit card complaints that can also call the fraud model as a tool.
3. An evaluation framework (golden question set, v1 vs v2 results).
4. A Streamlit demo app deployed on Streamlit Community Cloud.

## Folder structure
- data/raw: downloaded data (not committed)
- data/processed: cleaned data and small samples (committed)
- notebooks: exploration and model notebooks
- src: reusable Python code
- agent: agent code; agent/evals for evals
- app: Streamlit app
- docs: PRD, model card, eval report, case study, build log
- models: saved model files

## How to work with Tushar
- He is a PM learning the technical side. Explain every important decision in plain English, with credit card examples where possible.
- Prefer simple, readable code over clever code.
- Use the Python virtual environment in .venv.
- Never print, log or commit secrets. Never read the contents of the .env file.
- Before any git push, check that no .env file or API key is staged.
