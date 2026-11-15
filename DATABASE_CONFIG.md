# Database configuration

## Standard-port deployment

This revision targets PostgreSQL 18 on port **5432** on Raksasa. Activate its
connection defaults and guards together with the final cluster port change.
Database names, application roles, authentication and schedule times stay the
same. Earlier dated migration records below describe the temporary 5433 phase.

Keep the PostgreSQL 16 cluster registered and its original data intact, stopped
and without automatic startup after the handoff. Do not resume writes to an old
copy after PostgreSQL 18 writes without first reconciling the newer data.


Verified 14 November 2026 on Raksasa: production database `narrative`, PostgreSQL
18/main, Unix socket `/var/run/postgresql`, port `5433`, existing peer role
`narrative`, canonical database OID 739655886 (owner `gregb`). No credentials,
roles or HBA rules changed. Existing database/schema/table permissions and all
source data were preserved.

Both existing cron entries now invoke `/home/narrative/.local/bin/narrative-pg18-run`.
The wrapper sets explicit libpq parameters and `POSTGRES_DSN`, verifies the
canonical name/role/port/major/OID before executing an application, and exits on
identity failure. Times remain 08:00 and 23:00 Australia/Sydney. Account
`.profile` and `.bashrc` also select the same endpoint. The shared Python helper
is `modules/postgres.py`; its existing DSN/config/environment precedence remains
unchanged. No job was run merely for verification.

Fresh source and previous PG18 archives were independently restored and all 41
tables, eight sequence states, schema, ownership, ACLs and indexes checked. All
source/candidate data matched exactly. Native read-only application queries
passed, including 203 investigations and six datasets. PG18 indexes were built
under and verified against OS collation version 2.43.

PG16 `narrative` OID 217651739 remains closed (`ALLOW_CONNECTIONS=false`,
connection limit -1), with its original ACL. A specifically approved privileged
capture used limit 0 while briefly open; an ordinary account was actually
rejected, and the original closure was restored at 07:37:00 UTC. No source data
or collation metadata was changed. The previous PG18 copy is retained as
`narrative_pre_cutover_20261114`. Reconcile new PG18 writes before any rollback;
the temporary capture approval does not authorize reopening PG16 for writers.

Evidence and archive hashes:
`/var/backups/postgresql/remaining-small-apps-20261114T063000Z/narrative-privileged-capture/status.json`,
`narrative-candidate-recovery/status.json` and `narrative-cutover/status.json`
under the same evidence root.

The existing model definitions and setup guide are preserved in version control.
The scheduled investigation launcher uses `uv run --locked python` for both
listing and execution, runs from the project directory, preserves stderr and
nonzero exits, and consumes the listing without prematurely closing its pipe.
The project runtime follows `.python-version` (3.12) and `uv.lock`. The old
virtual-environment interpreter link was repaired to `/usr/bin/python3.12`.

The 14 November 12:00 UTC site run stopped at Git's dirty-worktree check; the
21:00 UTC investigation run terminated before processing because its old bare
`python` command was unavailable and its error output was discarded. New
launcher tests use a fake uv and never invoke model APIs or production jobs.
Ordinary scheduled acceptance after this repair remains pending. Existing
08:00/23:00 Australia/Sydney schedules are unchanged. No model seed SQL was
loaded and no additional paid processing or publication was initiated.
