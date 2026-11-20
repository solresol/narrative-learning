"""Durable UTC reservations for the single approved OpenAI smoke slice."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import os
import re
import sqlite3
import stat

from modules.nextgen_inference import canonical, strict_json


SLICE = "openai-smoke-v1"
SLICE_CAP = 3_000_000
MONTHLY_CAP = 45_000_000


class BudgetBlocked(RuntimeError):
    pass


def utc_now():
    return datetime.now(timezone.utc)


def state_path():
    return Path.home() / ".local/state/narrative-nextgen/ledger.sqlite3"


def check_private(info, file_type):
    if stat.S_IFMT(info.st_mode) != file_type or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise BudgetBlocked("expected a private user-owned state path or explicitly supplied key file")


def read_key(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as file:
        check_private(os.fstat(file.fileno()), stat.S_IFREG)
        key = file.read(4096).strip()
    if not re.fullmatch(rb"[A-Za-z0-9_-]{20,512}", key):
        raise BudgetBlocked("invalid dedicated OpenAI key file")
    return key.decode("ascii")


def open_ledger(path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    check_private(path.parent.lstat(), stat.S_IFDIR)
    old_umask = os.umask(0o077)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        with os.fdopen(fd, "wb") as file:
            check_private(os.fstat(file.fileno()), stat.S_IFREG)
        return sqlite3.connect(path)
    finally:
        os.umask(old_umask)


class Ledger:
    def __init__(self, conn):
        self.conn = conn
        self.conn.executescript("""
            PRAGMA journal_mode = DELETE;
            PRAGMA synchronous = FULL;
            CREATE TABLE IF NOT EXISTS launch (
                slice TEXT PRIMARY KEY, month TEXT NOT NULL, project TEXT NOT NULL,
                manifest TEXT NOT NULL, opened_at TEXT NOT NULL, outside_microusd INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS attempt (
                slice TEXT NOT NULL REFERENCES launch(slice), ordinal INTEGER NOT NULL,
                dataset TEXT NOT NULL, row_id TEXT NOT NULL, arm TEXT NOT NULL,
                status TEXT NOT NULL, reserved_at TEXT NOT NULL, reserve_microusd INTEGER NOT NULL,
                result BLOB, settled_at TEXT, cost_microusd INTEGER,
                PRIMARY KEY (slice, ordinal)
            );
        """)

    def start(self, month, project, manifest, outside, reserve):
        now = utc_now()
        if month != now.strftime("%Y-%m") or not 0 <= outside <= MONTHLY_CAP:
            raise BudgetBlocked("approval month or reconciled opening spend is invalid")
        if reserve > SLICE_CAP or outside + reserve > MONTHLY_CAP:
            raise BudgetBlocked("complete slice will not fit the approved budgets")
        try:
            with self.conn:
                self.conn.execute("INSERT INTO launch VALUES (?, ?, ?, ?, ?, ?)",
                                  (SLICE, month, project, manifest, now.isoformat(), outside))
        except sqlite3.IntegrityError:
            raise BudgetBlocked("this slice already has a ledger; inspect it before any new run") from None

    def reserve(self, ordinal, case, arm_name, amount):
        now = utc_now()
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            month, outside = self.conn.execute(
                "SELECT month, outside_microusd FROM launch WHERE slice = ?", (SLICE,)
            ).fetchone()
            if month != now.strftime("%Y-%m") or month != (now + timedelta(minutes=2)).strftime("%Y-%m"):
                raise BudgetBlocked("UTC accounting cutoff reached")
            if self.conn.execute("SELECT 1 FROM attempt WHERE status != 'settled'").fetchone():
                raise BudgetBlocked("an earlier attempt has unresolved billing")
            used = self.conn.execute(
                """SELECT coalesce(sum(coalesce(cost_microusd, reserve_microusd)), 0)
                   FROM attempt WHERE slice = ?""", (SLICE,)
            ).fetchone()[0]
            monthly_used = self.conn.execute(
                """SELECT coalesce(sum(coalesce(a.cost_microusd, a.reserve_microusd)), 0)
                   FROM attempt a JOIN launch l ON l.slice = a.slice WHERE l.month = ?""", (month,)
            ).fetchone()[0]
            if used + amount > SLICE_CAP or outside + monthly_used + amount > MONTHLY_CAP:
                raise BudgetBlocked("reservation would exceed the slice or monthly budget")
            self.conn.execute(
                """INSERT INTO attempt
                   (slice, ordinal, dataset, row_id, arm, status, reserved_at, reserve_microusd)
                   VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)""",
                (SLICE, ordinal, case.dataset, case.row_id, arm_name, now.isoformat(), amount),
            )

    def finish(self, ordinal, result, cost=None):
        status = "unknown" if cost is None else "settled"
        with self.conn:
            cursor = self.conn.execute(
                """UPDATE attempt SET status = ?, result = ?, cost_microusd = ?, settled_at = ?
                   WHERE slice = ? AND ordinal = ? AND status = 'pending'
                   AND (reserve_microusd >= ? OR ? IS NULL)""",
                (status, canonical(result), cost, utc_now().isoformat(), SLICE, ordinal, cost, cost),
            )
            if cursor.rowcount != 1:
                raise BudgetBlocked("settlement exceeded its reservation or the attempt is missing")

    def results(self):
        return results_from(self.conn)


def results_from(conn):
    return [
        {"dataset": dataset, "row_id": row_id, "arm": arm, "ledger_status": status,
         "reservation_microusd": reserve, **(strict_json(result) if result else {"outcome": "pending"})}
        for dataset, row_id, arm, status, reserve, result in conn.execute(
            """SELECT dataset, row_id, arm, status, reserve_microusd, result
               FROM attempt WHERE slice = ? ORDER BY ordinal""", (SLICE,)
        )
    ]
