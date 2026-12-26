# Deployment

How to publish the dashboard so anyone can open it from a link. The recommended host is **Streamlit Community Cloud**: it is free, deploys straight from a public GitHub repository, and is built for Streamlit apps.

## Do I need a database?

No. The dataset is about 10,000 rows. The dashboard loads the CSV once, caches it, and computes everything in memory.

## Before you deploy

1. **Decide on the data file.** The hosted app reads `data/superstore.csv` from the repository. The Superstore sample was originally distributed with Tableau and is widely available online, but check the terms of your copy. If you decide not to publish it, the app shows a clear "Data file not found" message instead of crashing, and you would need another way to provide the file.
2. **Remove files that should not be committed:** the `.venv/` folder and all `:Zone.Identifier` files. The `.gitignore` in the repo root does this.
3. **Commit `outputs/model_report.json`.** The Models page reads it.
4. **Run the tests** (`python -m pytest`) and check that the green tick shows on GitHub.
5. **Open every dashboard page locally once** (`streamlit run streamlit_app.py`). Rendering is the one thing the automated tests do not cover.
6. **Make the repository public.**

## Deploy on Streamlit Community Cloud

1. Go to <https://share.streamlit.io> and sign in with your GitHub account.
2. Choose **Create app** and pick your repository.
3. Branch: `main`. Main file path: `streamlit_app.py`.
4. Open **Advanced settings** and choose **Python 3.12** (the version tested in CI).
5. Pick a readable app address, then deploy. The first build installs `requirements.txt` and takes a few minutes.
6. Copy the final URL into the README's "Live demo" line.

The app finds `src/` and `data/` relative to `streamlit_app.py`, so no environment variables or secrets are needed.

## After it is live

- Open every page on the hosted version, with the filters changed, and compare a few numbers with the README (9,993 order lines, $2.30M sales, 12.5% margin).
- Free apps go to sleep after a period of no visits and wake when someone opens the link, so the first load can take a short while. Open the link yourself shortly before sharing it.
- Every push to `main` redeploys the app automatically.
- Add the link and a screenshot to the README and to your GitHub repository's "About" box.

## README snippet

Add near the top, under the title:

```markdown
![Tests](https://github.com/USER/REPO/actions/workflows/tests.yml/badge.svg)

**[Live demo](https://YOUR-APP-NAME.streamlit.app)**
```

## If something fails

| Symptom | Likely cause |
|---|---|
| "No module named …" during the build | A package is missing from `requirements.txt`. |
| "Data file not found" on the page | `data/superstore.csv` is not in the repository (check `.gitignore`). |
| The Models page says the report is missing | `outputs/model_report.json` was not committed. |
| Build fails on the Python version | Select Python 3.12 in Advanced settings. |
| The app is slow or restarts | The free tier is memory limited; reload, and check for very large files in the repo. |

## Optional: PostgreSQL

Not needed for the live demo. If you want to show SQL skills, add it as a separate feature: load the cleaned data into PostgreSQL, and let `load_data` read from it when a `DATABASE_URL` setting is present, falling back to the CSV otherwise. Keep the CSV as the default so the hosted demo and the tests never depend on a database.
