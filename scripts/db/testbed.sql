-- The jury testbed in the compose PostgreSQL (database energymind). Idempotent: safe to run on every start.
--
-- Schemas
--   testbed          the readings the services measure (read by em_app): readings, boundary, houses, manifest
--   testbed_truth    the answer key (events, scenarios): readable by em_inspector ONLY, refused to em_app and PUBLIC
--   testbed_overlay  tables em_app may write (a visitor's overlay rows)
--
-- Roles (passwords come from the environment, never from this file):
--   em_app        every service except the inspection service: reads testbed.*, writes testbed_overlay.*
--   em_inspector  the inspection service: reads testbed_truth.*
--
-- Apply with psql:   psql -v app_pw=... -v inspector_pw=... -f scripts/db/testbed.sql
-- or through scripts/db/load_testbed.py, which fills :'app_pw' / :'inspector_pw' from EM_APP_DB_PASSWORD /
-- EM_INSPECTOR_DB_PASSWORD (generated into .env by scripts/up.ps1 | up.sh) and applies the same text.

DO $$ BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'em_app') THEN CREATE ROLE em_app LOGIN; END IF;
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'em_inspector') THEN CREATE ROLE em_inspector LOGIN; END IF;
END $$;
ALTER ROLE em_app WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD :'app_pw';
ALTER ROLE em_inspector WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD :'inspector_pw';

CREATE SCHEMA IF NOT EXISTS testbed;
CREATE SCHEMA IF NOT EXISTS testbed_truth;
CREATE SCHEMA IF NOT EXISTS testbed_overlay;

-- readings: one row per house-step; ts is the grid's local time (timestamptz); the columns are the v4 CSVs' own
-- (a house holds only its own: a column it lacks is NULL on every row), then its reference readings (check meter,
-- roof sensor). Column names keep their case, so they are quoted.
CREATE TABLE IF NOT EXISTS testbed.readings (
    house_id text NOT NULL,
    ts timestamptz NOT NULL,
    "U_1" double precision,
    "I_1" double precision,
    "P_1" double precision,
    "Q_1" double precision,
    "S_1" double precision,
    "PF_1" double precision,
    "U_2" double precision,
    "I_2" double precision,
    "P_2" double precision,
    "Q_2" double precision,
    "S_2" double precision,
    "PF_2" double precision,
    "U_3" double precision,
    "I_3" double precision,
    "P_3" double precision,
    "Q_3" double precision,
    "S_3" double precision,
    "PF_3" double precision,
    "P_TOT" double precision,
    "Q_TOT" double precision,
    "S_TOT" double precision,
    "PF_TOT" double precision,
    "app_fridge_W" double precision,
    "app_lighting_and_misc_W" double precision,
    "app_tv_W" double precision,
    "app_network_equipment_W" double precision,
    "app_bedroom_1_plugs_W" double precision,
    "app_dining_room_plugs_W" double precision,
    "app_utility_room_W" double precision,
    "app_washing_machine_W" double precision,
    "app_oven_W" double precision,
    "app_air_conditioner_W" double precision,
    "grid_available" double precision,
    "check_meter_energy_kwh" double precision,
    "app_bedroom_2_plugs_W" double precision,
    "app_home_office_W" double precision,
    "app_water_heater_W" double precision,
    "app_dishwasher_W" double precision,
    "P_PV_W" double precision,
    "E_PV_kWh" double precision,
    "backup_mode_active" double precision,
    "transfer_switch_status" text,
    "backup_load_demand_w" double precision,
    "battery_capacity_kwh" double precision,
    "battery_energy_kwh" double precision,
    "battery_soc_percent" double precision,
    "battery_voltage_v" double precision,
    "battery_current_a" double precision,
    "battery_charge_power_w" double precision,
    "battery_discharge_power_w" double precision,
    "inverter_status" text,
    "backup_load_served_w" double precision,
    "unmet_backup_demand_w" double precision,
    "inverter_ac_output_w" double precision,
    "irradiance_w_m2" double precision,
    "module_temp_c" double precision,
    "app_tumble_dryer_W" double precision,
    PRIMARY KEY (house_id, ts)
);
CREATE INDEX IF NOT EXISTS readings_house_ts ON testbed.readings (house_id, ts);

-- the transformer meter: one row per step, the same timestamps
CREATE TABLE IF NOT EXISTS testbed.boundary (
    ts timestamptz PRIMARY KEY,
    transformer_loading_percent double precision,
    "transformer_P_kw" double precision,
    "transformer_Q_kvar" double precision,
    "transformer_U_pu" double precision,
    "other_feeders_P_kw" double precision
);

-- houses: type A = solar + battery, B = grid only; tier = the hardest scenario the house hosts (control: none)
CREATE TABLE IF NOT EXISTS testbed.houses (
    house_id text PRIMARY KEY,
    type text NOT NULL CHECK (type IN ('A', 'B')),
    tier text NOT NULL CHECK (tier IN ('easy', 'medium', 'hard', 'control')),
    primary_scenario text
);

-- manifest: what this load is. `catalogue` is the PUBLIC catalogue only (no window, no expected family or action).
CREATE TABLE IF NOT EXISTS testbed.manifest (
    dataset text PRIMARY KEY,
    houses jsonb NOT NULL,
    steps_per_house integer NOT NULL,
    row_count integer NOT NULL,
    seed integer NOT NULL,
    step_minutes integer NOT NULL,
    segments jsonb NOT NULL,
    catalogue jsonb NOT NULL,
    created_at timestamptz NOT NULL,
    content_hash text NOT NULL
);

-- the planned-maintenance calendar: gateway work the utility schedules, an OPERATIONAL record (not a label), so it
-- lives here, readable by em_app. Built by services/scripts/build_maintenance_calendar.py; end_ts exclusive.
CREATE TABLE IF NOT EXISTS testbed.maintenance_calendar (
    ref text NOT NULL,
    house_id text NOT NULL,
    start_ts timestamptz NOT NULL,
    end_ts timestamptz NOT NULL,
    kind text NOT NULL,
    PRIMARY KEY (ref, house_id)
);

-- the answer key
CREATE TABLE IF NOT EXISTS testbed_truth.events (
    event_id integer NOT NULL,
    house_id text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('fault', 'hard_negative')),
    label text NOT NULL,
    category text,
    family text NOT NULL,
    start_ts timestamptz NOT NULL,
    end_ts timestamptz NOT NULL,          -- exclusive
    block integer NOT NULL,
    in_history boolean NOT NULL,          -- before the test block: inside the 28 days of history
    scenario_id text,                     -- NULL: a v4 event that is not part of the jury scenarios (background)
    injected boolean NOT NULL,
    difficulty text,
    snr_est double precision,
    amplitude double precision,
    mimics text,
    params jsonb,
    PRIMARY KEY (event_id, house_id)
);
CREATE TABLE IF NOT EXISTS testbed_truth.scenarios (
    id text PRIMARY KEY,
    tier text NOT NULL CHECK (tier IN ('easy', 'medium', 'hard')),
    house text,
    houses jsonb NOT NULL,
    title text NOT NULL,
    description text NOT NULL,
    window_start timestamptz NOT NULL,
    window_end timestamptz NOT NULL,
    stream_start timestamptz NOT NULL,
    expected_family text NOT NULL,
    expected_cause text NOT NULL,
    expected_action_ids jsonb NOT NULL,
    value_drivers jsonb NOT NULL,
    event_ids jsonb NOT NULL,
    composition text
);
CREATE OR REPLACE VIEW testbed_truth.hard_negative_windows AS
    SELECT event_id, house_id, label AS kind, mimics, start_ts, end_ts, scenario_id, injected
    FROM testbed_truth.events WHERE kind = 'hard_negative';

-- tables em_app may write: a visitor's overlay rows (the Try-it overlay today is the services' file store)
CREATE TABLE IF NOT EXISTS testbed_overlay.overlay_rows (
    overlay_id text NOT NULL,
    house_id text NOT NULL,
    ts timestamptz NOT NULL,
    readings jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (overlay_id, house_id, ts)
);

-- ---------------------------------------------------------------------------------------------- privileges
REVOKE ALL ON SCHEMA testbed, testbed_truth, testbed_overlay FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA testbed, testbed_truth, testbed_overlay FROM PUBLIC;

-- the truth: em_inspector only. Refused to em_app by name as well (a later GRANT TO PUBLIC cannot reach it).
REVOKE ALL ON SCHEMA testbed_truth FROM em_app;
REVOKE ALL ON ALL TABLES IN SCHEMA testbed_truth FROM em_app;
GRANT USAGE ON SCHEMA testbed_truth TO em_inspector;
GRANT SELECT ON ALL TABLES IN SCHEMA testbed_truth TO em_inspector;
ALTER DEFAULT PRIVILEGES IN SCHEMA testbed_truth REVOKE ALL ON TABLES FROM PUBLIC;
ALTER DEFAULT PRIVILEGES IN SCHEMA testbed_truth REVOKE ALL ON TABLES FROM em_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA testbed_truth GRANT SELECT ON TABLES TO em_inspector;

-- the readings: em_app reads; em_inspector does not need them
REVOKE ALL ON SCHEMA testbed, testbed_overlay FROM em_inspector;
REVOKE ALL ON ALL TABLES IN SCHEMA testbed, testbed_overlay FROM em_inspector;
GRANT USAGE ON SCHEMA testbed TO em_app;
GRANT SELECT ON ALL TABLES IN SCHEMA testbed TO em_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA testbed GRANT SELECT ON TABLES TO em_app;

-- the overlay tables: em_app writes
GRANT USAGE ON SCHEMA testbed_overlay TO em_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA testbed_overlay TO em_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA testbed_overlay GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO em_app;
