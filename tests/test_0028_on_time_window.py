"""Spec 0028 — zamanında sayılma süresi 12 saat ve eski kayıtlara geriye dönük uygulanır."""
from datetime import date, timedelta

import forward_tracker as ft

DAY = date(2026, 12, 1)


def _record(hours_late, *, on_time_flag=False, asset="BTC-USD"):
    evaluated = ft.available_at("KRIPTO", DAY) + timedelta(hours=hours_late)
    ft.record(ft.ForwardDecision(
        asset=asset, strategy_version="V1", candle_day=DAY, decision="BEKLE", source="t",
        evaluated_at=evaluated, candle={"close": "1"}, on_time=on_time_flag, real_clock=True,
        regime="YUKSELEN", regime_version="REJIM-1"))
    return ft.get_decision(asset, "V1", DAY)


def test_ac02_old_late_flag_within_new_window_counts():
    """AC02 — Eski kuralla "sonradan" işaretlenmiş ama 12 saat içinde verilmiş karar artık zamanında sayılır."""
    stored = _record(5)
    assert stored.on_time is True and ft.status_text(stored) == "zamanında"
    assert ft.tracked_days("BTC-USD", "V1") == 1


def test_ac03_decision_later_than_window_stays_late():
    """AC03 — 12 saatten geç verilen karar "sonradan oluşturuldu" kalır ve sayılmaz."""
    stored = _record(13)
    assert stored.on_time is False and ft.tracked_days("BTC-USD", "V1") == 0


def test_ac04_stored_on_time_flag_is_kept():
    """AC04 — Kayıtta zamanında işaretli karar zamanında kalır."""
    assert _record(30, on_time_flag=True).on_time is True


def test_ac05_unknown_market_falls_back_to_stored_flag():
    """AC05 — Piyasası tanınmayan varlıkta kayıtlı bayrak geçerlidir."""
    assert _record(1, asset="EURUSD=X").on_time is False
