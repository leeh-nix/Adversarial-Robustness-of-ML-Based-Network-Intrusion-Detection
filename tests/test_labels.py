import pytest

from idsbase.data.labels import (
    CLASSES,
    FAMILIES,
    LABEL_ALIASES,
    add_label_columns,
    is_attempted,
    normalise_label,
)


@pytest.mark.parametrize(
    "raw",
    [
        "Web Attack \x96 Brute Force",
        "Web Attack � Brute Force",
        "Web Attack – Brute Force",
        " web attack  brute force ",
        "Web Attack - Brute Force",
    ],
)
def test_web_label_variants(raw):
    assert normalise_label(raw) == "web_bruteforce"


def test_unknown_label_raises():
    with pytest.raises(ValueError, match="Mystery"):
        normalise_label("Mystery Attack")


@pytest.mark.parametrize(
    "raw,cls",
    [
        ("BENIGN", "benign"),
        ("DoS slowloris", "dos_slowloris"),
        ("DoS Slowloris", "dos_slowloris"),
        ("PortScan", "portscan"),
        ("Portscan", "portscan"),
        ("Bot", "bot"),
        ("Botnet", "bot"),
        ("Web Attack � Sql Injection", "web_sqli"),
        ("Web Attack - SQL Injection", "web_sqli"),
        ("Web Attack - XSS", "web_xss"),
        ("FTP-Patator", "ftp_patator"),
        ("Infiltration - Portscan", "portscan"),
        ("Heartbleed", "heartbleed"),
    ],
)
def test_label_mapping(raw, cls):
    assert normalise_label(raw) == cls


def test_all_aliases_target_known_classes():
    assert set(LABEL_ALIASES.values()) <= set(CLASSES)
    assert set(LABEL_ALIASES.values()) == set(CLASSES)


def test_is_attempted():
    assert is_attempted("Botnet - Attempted")
    assert not is_attempted("Botnet")


def test_attempted_rows_dropped(corrected_df):
    out, logs, n_att = add_label_columns(corrected_df)
    assert n_att == 2 and logs[0].step == "attempted"
    assert logs[0].rows_in - logs[0].rows_out == 2
    assert len(out) == len(corrected_df) - 2
    assert set(out["y_binary"]) <= {0, 1}
    assert (out.loc[out.y_multi == "benign", "y_binary"] == 0).all()
    assert (out.loc[out.y_multi != "benign", "y_binary"] == 1).all()
    assert (out.loc[out.y_multi == "portscan", "family"] == "portscan").all()
    assert (out.label == "Infiltration - Portscan").sum() == 1
    assert out.loc[out.label == "Infiltration - Portscan", "y_multi"].iloc[0] == "portscan"


def test_attempted_benign_mode(corrected_df):
    out, logs, n_att = add_label_columns(corrected_df, attempted="benign")
    assert n_att == 2 and len(out) == len(corrected_df)
    assert logs[0].step == "attempted_relabelled"
    assert logs[0].rows_in == logs[0].rows_out
    att = out.loc[[10, 11]]
    assert (att["y_multi"] == "benign").all() and (att["y_binary"] == 0).all()
    assert (att["family"] == "benign").all()


def test_invalid_attempted_mode(corrected_df):
    with pytest.raises(ValueError):
        add_label_columns(corrected_df, attempted="keep")


def test_original_has_no_attempted(original_df):
    out, _, n_att = add_label_columns(original_df)
    assert n_att == 0 and len(out) == len(original_df)
    assert "web_bruteforce" in set(out["y_multi"])


def test_every_class_has_family():
    assert set(FAMILIES) == set(CLASSES)
    assert len(CLASSES) == 15 and CLASSES[-1] == "heartbleed"
    assert normalise_label("Infiltration - Portscan") == "portscan"
