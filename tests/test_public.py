from dff.data.public import load_car_parts, parse_tsf


def _tsf() -> str:
    header = "# demo\n@relation Car_Parts\n@attribute series_name string\n@attribute start_timestamp date\n" \
             "@frequency monthly\n@data\n"
    rows = [f"T{i}:1998-01-01 00-00-00:" + ",".join(str((i + j) % 3) for j in range(24)) for i in range(1, 6)]
    rows.append("T9:1998-01-01 00-00-00:" + ",".join(["0"] * 24))
    return header + "\n".join(rows) + "\n"


def test_parse_tsf_monthly():
    df = parse_tsf(_tsf())
    assert df["unique_id"].nunique() == 6
    assert len(df) == 6 * 24
    assert str(df["ds"].iloc[1].date()) == "1998-02-01"


def test_load_filters_inactive_series_and_fills_schema(tmp_path):
    p = tmp_path / "x.tsf"
    p.write_text(_tsf(), encoding="utf-8")
    df = load_car_parts(p, n_series=3, seed=1, min_nonzero=5)
    assert df["unique_id"].nunique() == 3
    assert "T9" not in set(df["unique_id"])
    assert (df["price"] == 1.0).all() and (df["promo"] == 0).all()
