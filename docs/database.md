# Optional PostgreSQL Source

By default the project reads `data/superstore.csv`. If you set a database address, the raw order lines are read from a PostgreSQL table instead. Everything after loading, including cleaning, analysis and the dashboard, is identical. It exists to show how the project works with a real database, and nothing depends on it: the tests, the notebooks and the hosted demo all use the CSV.

Requirement: R-DATA-06 in [business_requirements.md](business_requirements.md).

## How it works

```
data/superstore.csv --load_database.py--> table superstore_raw (raw rows, unchanged)
                                               |
DATABASE_URL set?  yes ---------------------->-+--> clean_data --> dashboard
                   no  --> read the CSV  ---------> clean_data --> dashboard
```

- The table holds the **raw** rows exactly as the CSV has them, plus a `line_no` column that keeps the original order. Cleaning stays in pandas, so there is one cleaning pipeline and the two sources cannot give different results. A test checks the cleaned data is identical.
- If the database cannot be used (server down, wrong password, table missing), the dashboard shows a yellow warning and uses the CSV. It never fails silently, and it never shows the password.
- The About page states which source is in use.

## Setup with your own PostgreSQL

1. Create a user and a database (in `psql`, as an administrator):

   ```sql
   CREATE USER superstore WITH PASSWORD 'choose-a-password';
   CREATE DATABASE superstore OWNER superstore;
   ```

2. Install the extra packages:

   ```bash
   pip install -r requirements-db.txt
   ```

3. Set the address in the terminal where you will run Python:

   ```bash
   # macOS / Linux / WSL
   export DATABASE_URL=postgresql://superstore:choose-a-password@localhost:5432/superstore
   ```

   ```powershell
   # Windows PowerShell
   $env:DATABASE_URL = "postgresql://superstore:choose-a-password@localhost:5432/superstore"
   ```

   Special characters in a password (`@`, `/`, `:`) must be URL-encoded, for example `@` becomes `%40`.

4. Load the data:

   ```bash
   python scripts/load_database.py
   ```

   Expected: `Wrote 9,994 rows to table 'superstore_raw' … and read them back.` The raw file has 9,994 rows; cleaning removes one repeated line, giving the 9,993 order lines the dashboard shows.

5. Start the dashboard:

   ```bash
   streamlit run streamlit_app.py
   ```

   The About page should say "Database table `superstore_raw` …".

To go back to the CSV, unset the variable (`unset DATABASE_URL`, or `Remove-Item Env:DATABASE_URL` in PowerShell).

## Setup with Docker instead

```bash
docker compose up -d
export DATABASE_URL=postgresql://superstore:superstore@localhost:5432/superstore
python scripts/load_database.py
```

The compose file starts PostgreSQL 16 on this computer only (`127.0.0.1`), with a persistent volume. `docker compose down -v` removes the data. Copy `.env.example` to `.env` to change the credentials. The Python code does not read `.env`; set `DATABASE_URL` in the shell as above.

## Safety notes

- Never commit a real password. `.env` is in `.gitignore`.
- Table names are validated before they are placed in SQL.
- The credentials in `docker-compose.yml` are defaults for local development only.
- The hosted demo should not set `DATABASE_URL` (see [deployment.md](deployment.md)).

## Troubleshooting

| Message or symptom | Likely cause |
|---|---|
| "No database address" | `DATABASE_URL` is not set in this terminal. |
| "Reading from PostgreSQL needs extra packages" | Run `pip install -r requirements-db.txt`. |
| Connection refused or timed out | PostgreSQL is not running, or the host or port is wrong. |
| Password authentication failed | Wrong password, or special characters not URL-encoded. |
| "Could not read table 'superstore_raw'" | Run `python scripts/load_database.py` first. |
| Dashboard shows the yellow warning and "CSV file" | The database could not be used; the warning text says why. |

## What is tested

- URL handling and password hiding.
- Writing and reading back give identical data, in the original row order.
- Cleaning gives the same result from the database and the CSV.
- Fallback to the CSV, with a notice and no password.
- The load script, including a missing address and a missing CSV.

These tests run on SQLite, so they need no server. The PostgreSQL-specific part is one `create_engine` call, so check a real server by following the steps above.
