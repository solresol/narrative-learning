from types import SimpleNamespace
import pytest
from modules.baseline_data import load_data, resolve_split_id


CONFIG = SimpleNamespace(table_name="subjects", primary_key="ID", splits_table="subject_splits")


class Connection:
    def __init__(self, splits=(1,), rows=None):
        self.splits = splits
        self.rows = rows if rows is not None else [("a", 1, False, False), ("b", 0, True, False), ("c", 1, True, True)]
        self.queries = []
    def cursor(self):
        return self
    def execute(self, query, params=None):
        self.queries.append((query, params))
        self.is_split_query = "DISTINCT split_id" in query
        self.description = [(name,) for name in ["id", "outcome", "holdout", "validation"]]
    def fetchall(self):
        return [(x,) for x in self.splits] if self.is_split_query else self.rows


def test_single_split_is_selected_and_filtered():
    conn = Connection()
    train, test = load_data(conn, CONFIG)
    assert train.id.tolist() == ["a"]
    assert test.id.tolist() == ["b"]
    assert "WHERE s.split_id = %s" in conn.queries[-1][0]
    assert conn.queries[-1][1] == (1,)


def test_multiple_splits_need_explicit_choice():
    with pytest.raises(ValueError, match="explicit"):
        load_data(Connection(splits=(1, 2)), CONFIG)


def test_explicit_split_is_parameterized():
    conn = Connection(splits=(1, 2))
    load_data(conn, CONFIG, 2)
    assert conn.queries[-1][1] == (2,)


def test_unknown_split_rejected_before_data_read():
    with pytest.raises(ValueError, match="Unknown"):
        resolve_split_id(Connection(), CONFIG, 99)


def test_duplicate_subjects_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        load_data(Connection(rows=[("a", 0, False, False), ("a", 1, True, False)]), CONFIG)


def test_invalid_flags_rejected():
    with pytest.raises(ValueError, match="holdout"):
        load_data(Connection(rows=[("a", 0, False, True)]), CONFIG)


def test_invalid_sql_identifier_rejected():
    config = SimpleNamespace(splits_table="a; DROP TABLE a")
    with pytest.raises(ValueError, match="identifier"):
        resolve_split_id(Connection(), config)


def test_evaluation_metadata_binds_cohort_and_is_order_invariant():
    from modules.baseline_data import evaluation_metadata
    train, test = load_data(Connection(), CONFIG)
    first = evaluation_metadata(CONFIG, 1, train, test)
    assert first["split_id"] == 1
    assert first["test_rows"] == 1
    assert first == evaluation_metadata(CONFIG, 1, train.iloc[::-1], test.iloc[::-1])
    assert first["training_ids_sha256"] != first["test_ids_sha256"]
