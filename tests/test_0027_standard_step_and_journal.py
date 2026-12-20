"""Spec 0027 — sanal takipte standart miktar adımı ve kalıcı tahmin karnesi."""
import json
from datetime import timedelta
from decimal import Decimal

import pandas as pd

import forward_runner
import forward_tracker as ft
import prediction_tracker as pt
import storage
from config import ForwardConfig
from conftest import make_ohlcv
from data_fetchers import process_data


def _frame():
    raw = make_ohlcv()
    raw.index = raw.index.tz_localize("UTC")
    frame, _ = process_data(raw, "fixture")
    return frame


def _run(frame, *, predict=False):
    day = frame.index[-1].date()
    now = ft.available_at("KRIPTO", day)
    return forward_runner.run(now, real_clock=True, fetch=lambda s: (frame, "fixture"), include_ml=False,
                              symbols=["BTC-USD"], clock=lambda: now + timedelta(minutes=1),
                              follow_trend=False, predict=predict)


def _spy_backtest(monkeypatch):
    import technical_analysis

    seen = []
    real = technical_analysis.run_v1_strategy_backtest

    def spy(*args, **kwargs):
        seen.append(kwargs.get("quantity_step"))
        return real(*args, **kwargs)

    monkeypatch.setattr(technical_analysis, "run_v1_strategy_backtest", spy)
    return seen


def test_ac01_asset_without_step_gets_virtual_trades_with_standard_step(monkeypatch):
    """AC01 — Adımı girilmemiş varlıkta sanal işlem hesaplanır, "varsayımlar eksik" notu yazılmaz."""
    seen = _spy_backtest(monkeypatch)
    report = _run(_frame())
    assert seen == [ForwardConfig.DEFAULT_QUANTITY_STEP]
    assert not any("varsayımlar eksik" in n for n in report.notes)


def test_ac02_entered_step_wins_over_standard_step(monkeypatch):
    """AC02 — Elle girilmiş adım standart adımın önüne geçer."""
    import trade_settings

    trade_settings.save_raw("BTC-USD", {"quantity_step": "0.001"})
    seen = _spy_backtest(monkeypatch)
    _run(_frame())
    assert seen == [Decimal("0.001")]


def test_ac03_assumptions_show_standard_step_label():
    """AC03 — Kaydın varsayımlarında standart adım "(standart)" etiketiyle görünür; depodaki ayar değişmez."""
    frame = _frame()
    _run(frame)
    version = ft.versions("BTC-USD")[0]
    decision = ft.get_decision("BTC-USD", version, frame.index[-1].date())
    assert decision.assumptions["miktar adımı"] == "0.00000001 (standart)"
    assert storage.read_doc(storage.TRADE_SETTINGS_KEY) is None


def _df(n=30, start="2026-01-01"):
    idx = pd.date_range(start, periods=n, freq="D", tz="UTC")
    return pd.DataFrame({"Close": [100.0 + i for i in range(n)]}, index=idx)


def test_ac04_prediction_is_stored_and_read_back_without_a_file(monkeypatch, tmp_path):
    """AC04 — Tahmin kaydı kayıt deposuna yazılır ve dosya olmadan yeniden okunur."""
    monkeypatch.setattr(pt.FileConfig, "PREDICTIONS_LOG_FILE", str(tmp_path / "yok.json"))
    df = _df()
    pt.record_prediction("BTC-USD", "1d", df, [], [110.0] * 15, 42)
    assert not (tmp_path / "yok.json").exists()
    storage.reset_engine()
    recs = pt.evaluate_predictions("BTC-USD", "1d", df)
    assert len(recs) == 1 and recs[0]["anchor"] == str(df.index[-1])
    assert storage.read_doc("predictions|BTC-USD|1d")[0]["pred_end_price"] == 110.0


def test_ac05_unreadable_store_never_raises(monkeypatch):
    """AC05 — Depo okunamazsa karne hata yükseltmez, boş liste döner."""
    def broken(key):
        raise storage.StorageAccessError("x")

    monkeypatch.setattr(storage, "read_doc", broken)
    df = _df()
    pt.record_prediction("BTC-USD", "1d", df, [], [110.0] * 15, 42)
    assert pt.evaluate_predictions("BTC-USD", "1d", df) == []


def test_ac06_matured_prediction_is_scored_and_persisted():
    """AC06 — Ufku dolan tahmin puanlanır ve depoda kalıcıdır."""
    df = _df(40)
    pt.record_prediction("BTC-USD", "1d", df.iloc[:20], [], [130.0] * 15, 42)
    pt.evaluate_predictions("BTC-USD", "1d", df)
    stored = storage.read_doc("predictions|BTC-USD|1d")[0]
    assert stored["outcome"]["direction_hit"] is True and stored["progress"] is None
    assert pt.get_track_record(pt.evaluate_predictions("BTC-USD", "1d", df))["n"] == 1


def test_ac07_no_write_when_nothing_changed(monkeypatch):
    """AC07 — Puanlamada değişiklik yoksa depoya yazılmaz."""
    df = _df(40)
    pt.record_prediction("BTC-USD", "1d", df.iloc[:20], [], [130.0] * 15, 42)
    pt.evaluate_predictions("BTC-USD", "1d", df)
    writes = []
    real = storage.write_doc
    monkeypatch.setattr(storage, "write_doc", lambda k, p: (writes.append(k), real(k, p)))
    pt.evaluate_predictions("BTC-USD", "1d", df)
    assert writes == []


def test_ac08_runner_journals_daily_prediction(monkeypatch):
    """AC08 — Takip işi varlığın 1d tahminini karneye kaydeder."""
    import ml_models

    monkeypatch.setattr(ml_models, "calculate_smart_prediction_FIXED", lambda df: ([], [1.0] * 15, 10))
    frame = _frame()
    _run(frame, predict=True)
    recs = storage.read_doc("predictions|BTC-USD|1d")
    assert len(recs) == 1 and recs[0]["anchor"] == str(frame.index[-1])


def test_ac08_prediction_failure_does_not_stop_tracking(monkeypatch):
    """AC08 — Tahmin hatası takibi durdurmaz; not düşer, karar kaydedilir, çalışma başarısız sayılmaz."""
    import ml_models

    def boom(df):
        raise RuntimeError("x")

    monkeypatch.setattr(ml_models, "calculate_smart_prediction_FIXED", boom)
    report = _run(_frame(), predict=True)
    assert report.recorded
    assert any("AI tahmini kaydedilemedi" in n for n in report.notes)
    assert ft.last_successful_run() is not None


def test_ac09_legacy_file_records_are_migrated(monkeypatch, tmp_path):
    """AC09 — Eski yerel dosyadaki kayıtlar depoya taşınır."""
    df = _df(40)
    legacy = tmp_path / "predictions_log.json"
    record = {"anchor": str(df.index[5]), "anchor_price": 105.0, "horizon": 15, "pred_end_price": 120.0,
              "pred_change_pct": 14.286, "ai_score": 1.0, "outcome": None, "progress": None}
    legacy.write_text(json.dumps({"BTC-USD|1d": [record]}), encoding="utf-8")
    monkeypatch.setattr(pt.FileConfig, "PREDICTIONS_LOG_FILE", str(legacy))
    pt.evaluate_predictions("BTC-USD", "1d", df)
    stored = storage.read_doc("predictions|BTC-USD|1d")
    assert len(stored) == 1 and stored[0]["outcome"] is not None
