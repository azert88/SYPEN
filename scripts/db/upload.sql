-- The registry of bring-your-own-data loads (scripts/db/load_upload.py). Idempotent: applied on every load, as the OWNER.
--
-- Each upload lives in its own schema `upload_<id>` (readings, boundary, houses; SELECT for em_app only). This schema,
-- `datasets`, holds one row per upload and is readable by nobody but the owner: no service role has a grant on it.

CREATE SCHEMA IF NOT EXISTS datasets;
CREATE TABLE IF NOT EXISTS datasets.upload_registry (
    id text PRIMARY KEY,
    loaded_at timestamptz NOT NULL,
    houses jsonb NOT NULL,
    row_count integer NOT NULL,
    first_ts timestamptz NOT NULL,
    last_ts timestamptz NOT NULL
);
REVOKE ALL ON SCHEMA datasets FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA datasets FROM PUBLIC;
