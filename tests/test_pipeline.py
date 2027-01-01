"""Demos required by brief, run against the real pipeline:
rerun no duplicates; shipped gold has zero corrected rows / no synthetic
values, and the labelled SYNTHETIC correction fixture (tests/fixtures/,
24 hourly values) supersedes only when copied into a temp raw copy
(version/corrected/quality_flags in temp gold); a late-arriving older forecast
run, held back from a temp copy of the raw data and then added with a
later ingested_at in its manifest, does not displace the newer run;
a tampered raw file fails the manifest SHA-256 check before processing.
Real data is untouched by the temp-copy tests.
Run: python tests/test_pipeline.py"""
import csv, hashlib, json, shutil, sys, tempfile
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"src"))
import pipeline

def gold_checksum():
    d = pd.read_csv(ROOT/"data/gold/district_hour_reanalysis.csv.gz")
    return len(d), hashlib.sha256(pd.util.hash_pandas_object(
        d.sort_values(["state_code","district","valid_time_utc"]).reset_index(drop=True)).values.tobytes()).hexdigest()[:16]

def test_rerun_idempotent():
    pipeline.main(); n1, h1 = gold_checksum()
    pipeline.main(); n2, h2 = gold_checksum()
    assert (n1, h1) == (n2, h2), "rerun changed gold"
    d = pd.read_csv(ROOT/"data/gold/district_hour_reanalysis.csv.gz")
    assert not d.duplicated(["state_code","district","valid_time_utc"]).any()
    print(f"PASS rerun idempotent: {n1} rows checksum {h1}")

def test_correction_supersedes():
    # Shipped gold must contain NO synthetic values and zero corrected
    # rows: the synthetic Pune correction is a test fixture only
    # (tests/fixtures/), never in data/raw/corrections/.
    assert not list((ROOT/"data/raw/corrections").glob("*.json")), \
        "correction file in shipped data/raw/corrections/"
    corr = sorted((ROOT/"tests/fixtures").glob("SYNTHETIC_*.json"))
    assert len(corr) == 1, corr
    c = json.loads(corr[0].read_text())
    assert c["synthetic"] is True and len(set(c["hourly_values_utc"])) == 24
    d = pd.read_csv(ROOT/"data/gold/district_hour_reanalysis.csv.gz")
    assert int(d.corrected.sum()) == 0 and (d.version == 1).all(), "corrected rows in shipped gold"
    assert not d.quality_flags.fillna("").str.contains("corrected").any()
    st = pd.read_csv(ROOT/"data/gold/state_hour_reanalysis.csv")
    assert int(st.corrected.sum()) == 0 and (st.version == 1).all()
    assert not st.quality_flags.fillna("").str.contains("corrected").any()
    pune = d[(d.district == "Pune") & d.valid_time_utc.str.startswith("2026-12-17")] \
        .sort_values("valid_time_utc")
    assert len(pune) == 24
    assert not all(abs(a - b) < 1e-9 for a, b in zip(pune.temp_c, c["hourly_values_utc"])), \
        "synthetic Pune values present in shipped gold"
    audit = pd.read_csv(ROOT/"outputs/correction_audit.csv")
    assert len(audit) == 0, audit
    # Mechanism proof on a temp copy only: fixture copied into the temp
    # raw/corrections/, pipeline run there; real data untouched.
    with tempfile.TemporaryDirectory() as tmp:
        raw, dirs, _ = _temp_raw(tmp)
        (raw/"corrections").mkdir(exist_ok=True)
        shutil.copy(corr[0], raw/"corrections"/corr[0].name)
        pipeline.main(raw=raw, **dirs)
        td = pd.read_csv(dirs["gold"]/"district_hour_reanalysis.csv.gz")
        tpune = td[(td.district == "Pune") & td.valid_time_utc.str.startswith("2026-12-17")] \
            .sort_values("valid_time_utc")
        assert len(tpune) == 24
        assert all(abs(a - b) < 1e-9 for a, b in zip(tpune.temp_c, c["hourly_values_utc"])), tpune.temp_c.tolist()
        assert (tpune.version == 2).all() and tpune.corrected.all()
        assert tpune.quality_flags.fillna("").str.contains("corrected").all(), tpune.quality_flags.tolist()
        other = td[(td.district == "Pune") & ~td.valid_time_utc.str.startswith("2026-12-17")]
        assert (other.version == 1).all() and not other.corrected.any()
        assert not other.quality_flags.fillna("").str.contains("corrected").any()
        tst = pd.read_csv(dirs["gold"]/"state_hour_reanalysis.csv")
        mh17 = tst[(tst.state_code == "MH") & tst.valid_time_utc.str.startswith("2026-12-17")]
        assert (mh17.version == 2).all() and mh17.corrected.all()  # Pune cells contribute
        assert mh17.quality_flags.fillna("").str.contains("corrected").all()
        assert not tst[tst.state_code == "KA"].corrected.any()
        assert not tst[tst.state_code == "KA"].quality_flags.fillna("").str.contains("corrected").any()
        silver = pd.read_csv(dirs["silver"]/"grid_hour_reanalysis.csv.gz")
        assert set(silver[silver.district == "Pune"].version) == {1, 2}, "both versions retained in silver"
        taudit = pd.read_csv(dirs["out"]/"correction_audit.csv")
        assert len(taudit) == 1 and bool(taudit.synthetic[0]) is True
    print(f"PASS correction: shipped gold 0 corrected rows / no synthetic values; "
          f"fixture on temp copy supersedes Pune 17Dec temp old mean {taudit.old_district_day_mean[0]} "
          f"-> synthetic hourly mean {taudit.new_district_day_mean[0]}, temp gold "
          f"version=2/corrected/quality_flags=corrected, silver keeps v1+v2")

def _temp_raw(tmp, include_run=None):
    """Copy the pipeline's raw inputs to a temp dir. If include_run is a
    run date, that run's files are held back (and left out of the temp
    manifest). Returns (dirs dict, held-back file names)."""
    raw = Path(tmp)/"raw"; raw.mkdir(parents=True)
    held = []
    keep_prefixes = ("era5_archive_", "gfs_run", "geoboundaries_", "grid_points.json")
    for f in sorted((ROOT/"data/raw").iterdir()):
        if not f.is_file() or not f.name.startswith(keep_prefixes):
            continue
        if include_run and f.name.startswith(f"gfs_run{include_run}_"):
            held.append(f.name); continue
        shutil.copy(f, raw/f.name)
    if (ROOT/"data/raw/corrections").is_dir():
        shutil.copytree(ROOT/"data/raw/corrections", raw/"corrections")
    with open(ROOT/"data/raw/manifest.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if (raw/r["file"]).is_file()]
    with open(raw/"manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file","url","bytes","sha256","ingested_at"])
        w.writeheader(); w.writerows(rows)
    dirs = {k: Path(tmp)/k for k in ("bronze","silver","gold","out")}
    return raw, dirs, held

def test_late_forecast_run():
    """Real pipeline, temp data: hold back the 17 Dec run, run; then add
    its files with ingested_at 21 Dec (after the 20 Dec run arrived),
    run again. The newer 20 Dec run must still be the as-of choice, and
    before the late arrival the 17 Dec run must be unknown."""
    with tempfile.TemporaryDirectory() as tmp:
        raw, dirs, held = _temp_raw(tmp, include_run="2026-12-17")
        assert len(held) == 5, held
        pipeline.main(raw=raw, **dirs)
        fc = pd.read_csv(dirs["gold"]/"district_hour_forecast.csv.gz")
        assert not fc.run_time_utc.str.startswith("2026-12-17").any(), "held-back run leaked in"
        best = pipeline.forecast_asof(fc, "2026-12-20T12:00")
        assert best.run_time_utc.str.startswith("2026-12-20").all(), best.run_time_utc.unique()
        # Late arrival: add the held-back files, manifest ingested_at = 21 Dec.
        for name in held:
            shutil.copy(ROOT/"data/raw"/name, raw/name)
        with open(ROOT/"data/raw/manifest.csv", newline="") as fh:
            orig = {r["file"]: r for r in csv.DictReader(fh)}
        with open(raw/"manifest.csv", newline="") as fh:
            rows = list(csv.DictReader(fh))
        for name in held:
            row = dict(orig[name]); row["ingested_at"] = "2026-12-21T00:00:00Z"
            rows.append(row)
        with open(raw/"manifest.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["file","url","bytes","sha256","ingested_at"])
            w.writeheader(); w.writerows(sorted(rows, key=lambda r: r["file"]))
        pipeline.main(raw=raw, **dirs)
        fc = pd.read_csv(dirs["gold"]/"district_hour_forecast.csv.gz")
        late = fc[fc.run_time_utc.str.startswith("2026-12-17")]
        assert len(late) > 0 and (late.ingested_at == "2026-12-21T00:00:00Z").all()
        # As-of 20 Dec noon the late run was not yet ingested: 20 Dec run wins.
        best = pipeline.forecast_asof(fc, "2026-12-20T12:00")
        assert best.run_time_utc.str.startswith("2026-12-20").all(), best.run_time_utc.unique()
        # Even after it arrives, the newer run still wins.
        best = pipeline.forecast_asof(fc, "2026-12-21T12:00")
        assert best.run_time_utc.str.startswith("2026-12-20").all(), best.run_time_utc.unique()
        # As-of 17 Dec noon (before arrival): best known was the 16 Dec run.
        best = pipeline.forecast_asof(fc, "2026-12-17T12:00")
        assert best.run_time_utc.str.startswith("2026-12-16").all(), best.run_time_utc.unique()
    print("PASS late forecast run (temp pipeline): held-back 17Dec run added with "
          "ingested_at 21Dec never displaces 20Dec run; as-of views respect arrival")

def test_hash_mismatch_stops():
    with tempfile.TemporaryDirectory() as tmp:
        raw, dirs, _ = _temp_raw(tmp)
        victim = raw/"era5_archive_batch0.json"
        data = bytearray(victim.read_bytes()); data[100] ^= 0xFF
        victim.write_bytes(bytes(data))
        try:
            pipeline.main(raw=raw, **dirs)
        except ValueError as e:
            assert "SHA-256" in str(e), e
            print(f"PASS hash check: tampered copy stopped before processing ({e})")
            return
        raise AssertionError("tampered raw file was not caught by manifest check")

if __name__ == "__main__":
    test_rerun_idempotent(); test_correction_supersedes()
    test_late_forecast_run(); test_hash_mismatch_stops()
    print("ALL TESTS PASS")
