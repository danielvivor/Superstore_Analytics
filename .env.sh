#!/usr/bin/env bash

set -a
source .env
set +a

export DATABASE_URL="$(python -c 'import os; from sqlalchemy.engine import URL; print(URL.create("postgresql+psycopg", username=os.environ["POSTGRES_USER"], password=os.environ["POSTGRES_PASSWORD"], host="localhost", port=5432, database=os.environ["POSTGRES_DB"]).render_as_string(hide_password=False))')"
