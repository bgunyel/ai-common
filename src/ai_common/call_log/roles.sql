-- The two roles that use the call log, and exactly what each may do:
--
--   llm_log_writer   the applications. Adds rows, and reads only the ids, times
--                    and states it needs to complete its own rows. It cannot read
--                    a cost, an error or a model's text.
--   llm_log_reader   the analysis. Reads everything and changes nothing.
--
-- Run it after the migrations, with the login that owns the tables, and again
-- after an update of ai-common that changes it: it takes away what the roles had
-- and grants what is written here. It sets no password.
-- scripts/create_call_log_roles.py runs it and sets the passwords.
--
-- The writer's columns are the ones the statements in repos/statements.py use.
-- src/tests/call_log/test_roles.py fails when the two differ.

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'llm_log_writer') THEN
        CREATE ROLE llm_log_writer LOGIN;
    END IF;
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'llm_log_reader') THEN
        CREATE ROLE llm_log_reader LOGIN;
    END IF;
END $$;

-- SUPERUSER, REPLICATION and BYPASSRLS cannot be named here on Supabase, where
-- `postgres` is not a superuser. They are off on a new role, and checked below.
ALTER ROLE llm_log_writer WITH LOGIN NOCREATEDB NOCREATEROLE NOINHERIT;
ALTER ROLE llm_log_reader WITH LOGIN NOCREATEDB NOCREATEROLE NOINHERIT;

-- A default and not a lock: a session can turn it off. What stops the reader from
-- writing is that it is granted SELECT and nothing else.
ALTER ROLE llm_log_reader SET default_transaction_read_only = on;
ALTER ROLE llm_log_reader SET statement_timeout = '60s';
ALTER ROLE llm_log_reader SET idle_in_transaction_session_timeout = '60s';

-- Taking away a table's privileges takes away those on its columns too.
REVOKE ALL ON ALL TABLES IN SCHEMA llm_log FROM llm_log_writer, llm_log_reader;
REVOKE ALL ON SCHEMA llm_log FROM PUBLIC, llm_log_writer, llm_log_reader;
GRANT USAGE ON SCHEMA llm_log TO llm_log_writer, llm_log_reader;

GRANT INSERT ON llm_log.llm_run, llm_log.llm_call, llm_log.llm_attempt TO llm_log_writer;

-- The end of a run.
GRANT SELECT (run_id, project) ON llm_log.llm_run TO llm_log_writer;
GRANT UPDATE (finished_at, seam_matched, seam_unmatched, updated_at)
    ON llm_log.llm_run TO llm_log_writer;

-- The enrichment sweep: find the attempts that still lack OpenRouter's record,
-- and write it.
GRANT SELECT (
    attempt_id, run_id, llm_server, started_at, http_status,
    generation_id, generation_id_header,
    enriched_at, enrichment_outcome, enrich_attempts, last_enrich_attempt_at
) ON llm_log.llm_attempt TO llm_log_writer;
GRANT UPDATE (
    enriched_at, enrichment_outcome, enrich_attempts, last_enrich_attempt_at,
    routing_chain, latency, generation_record, updated_at
) ON llm_log.llm_attempt TO llm_log_writer;

GRANT SELECT ON llm_log.llm_run, llm_log.llm_call, llm_log.llm_attempt TO llm_log_reader;

DO $$
DECLARE
    found text;
BEGIN
    SELECT string_agg(rolname, ', ') INTO found FROM pg_roles
        WHERE rolname IN ('llm_log_writer', 'llm_log_reader')
          AND (rolsuper OR rolreplication OR rolbypassrls OR rolcreatedb OR rolcreaterole OR rolinherit);
    IF found IS NOT NULL THEN
        RAISE EXCEPTION 'has a privileged attribute: %', found;
    END IF;
    SELECT string_agg(r.rolname, ', ') INTO found
        FROM pg_auth_members m JOIN pg_roles r ON r.oid = m.member
        WHERE r.rolname IN ('llm_log_writer', 'llm_log_reader');
    IF found IS NOT NULL THEN
        RAISE EXCEPTION 'is a member of another role: %', found;
    END IF;
END $$;
