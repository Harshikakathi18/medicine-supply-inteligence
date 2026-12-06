# Project rules
Project: AI medicine supply intelligence platform (hackathon).
Stack: Python 3.11, pandas, numpy, statsmodels, plotly, streamlit, pytest.
Structure: data/, engine/, tests/, app.py, README.md, PROMPTS.md
Rules:
- Keep code simple, typed, and commented where logic is non-obvious.
- Each engine module is a pure function over DataFrames, with pytest tests.
- Never hardcode secrets. Use .env and python-dotenv.
- All recommendations must include a plain-English reason.
- Transfers are PROPOSALS with status "Pending approval". Never auto-execute.
- After every change, run pytest and fix failures before reporting done.