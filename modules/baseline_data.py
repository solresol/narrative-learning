"""Read baseline data from one explicit split, never a union of experiments."""
import re
import pandas as pd


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError("Invalid configured SQL identifier")
    return value.lower()


def available_split_ids(conn, config):
    cur = conn.cursor()
    cur.execute(f"SELECT DISTINCT split_id FROM {identifier(config.splits_table)} ORDER BY split_id")
    return [row[0] for row in cur.fetchall()]


def resolve_split_id(conn, config, split_id=None):
    available = available_split_ids(conn, config)
    if split_id is None:
        if len(available) != 1:
            raise ValueError(f"Choose an explicit split_id from {available}; cannot combine splits")
        return available[0]
    if isinstance(split_id, bool) or not isinstance(split_id, int) or split_id not in available:
        raise ValueError(f"Unknown split_id {split_id}; available: {available}")
    return split_id


def load_data(conn, config, split_id=None):
    selected = resolve_split_id(conn, config, split_id)
    table = identifier(config.table_name)
    splits = identifier(config.splits_table)
    key = identifier(config.primary_key)
    cur = conn.cursor()
    cur.execute(f"""SELECT t.*, s.holdout, s.validation
                    FROM {table} t JOIN {splits} s ON t.{key} = s.{key}
                    WHERE s.split_id = %s""", (selected,))
    rows = cur.fetchall()
    df = pd.DataFrame(rows, columns=[col[0].lower() for col in cur.description])
    if df[key].duplicated().any() or df[key].isna().any():
        raise ValueError("Duplicate or missing subject IDs in the selected split")
    if df[["holdout", "validation"]].isna().any().any():
        raise ValueError("Missing split membership flags")
    if ((df["validation"] == True) & (df["holdout"] == False)).any():
        raise ValueError("Validation rows must be holdout rows")
    df = df.drop(columns=["decodex"], errors="ignore")
    return df[df["holdout"] == False].copy(), df[(df["holdout"] == True) & (df["validation"] == False)].copy()


def evaluation_metadata(config, split_id, train_df, test_df):
    """Small companion record binding exported metrics to exact subject IDs."""
    import hashlib
    import json
    key = identifier(config.primary_key)
    def cohort_hash(frame):
        ids = sorted(str(value) for value in frame[key])
        return hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return {"split_id": split_id, "primary_key": key,
            "training_rows": len(train_df), "test_rows": len(test_df),
            "training_ids_sha256": cohort_hash(train_df),
            "test_ids_sha256": cohort_hash(test_df),
            "metric": "accuracy", "interval": "95% Clopper-Pearson lower bound"}
