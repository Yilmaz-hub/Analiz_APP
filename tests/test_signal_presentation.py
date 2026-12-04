"""Spec 0025 — eski SAT soğuma sunumu ve RSI < 25 aşırı satım notu testleri."""
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
import inspect

import pandas as pd
import pytest

from conftest import make_ohlcv
from data_fetchers import process_data
from signal_engine import CompositeSignal, generate_stable_signal, replay_stable_state
import signal_presentation as sp
import theme
from trade_decisions import Position, PositionState, Signal, decide_action


def _closed_frame(closes, rsi_last=None, *, freq="D", start="2026-10-01"):
    idx = pd.date_range(start=start, periods=len(closes), freq=freq, tz="UTC")
    values = [float(c) for c in closes]
    data = {
        "Open": values,
        "High": [v + 1.0 for v in values],
        "Low": [v - 1.0 for v in values],
        "Close": values,
        "Volume": [1000.0] * len(values),
    }
    if rsi_last is not None:
        rsis = [50.0] * len(values)
        rsis[-1] = rsi_last
        data["RSI"] = rsis
    return pd.DataFrame(data, index=idx)


def _fresh_daily(frame):
    frame = frame.copy()
    frame["Open"] = frame["Open"].clip(lower=frame["Low"], upper=frame["High"])
    yesterday = datetime.now(UTC).date() - timedelta(days=1)
    frame.index = pd.date_range(end=pd.Timestamp(yesterday), periods=len(frame), freq="D", tz="UTC")
    return frame


def _weekly_with_open_bar(frame):
    """generate_stable_signal('1wk') ve closed_bars_for_signal('1wk') açık son mumu atar;
    kapanmış son mumun hedef seri olması için sona bir açık hafta mumu eklenir."""
    closed = frame.copy()
    closed["Open"] = closed["Open"].clip(lower=closed["Low"], upper=closed["High"])
    last_sunday = datetime.now(UTC).date() - timedelta(days=7)
    closed.index = pd.date_range(end=pd.Timestamp(last_sunday), periods=len(closed), freq="W", tz="UTC")
    extra = closed.iloc[[-1]].copy()
    extra.index = pd.DatetimeIndex([closed.index[-1] + pd.Timedelta(days=7)])
    return pd.concat([closed, extra])


def _sat_signal(verdict="GÜÇLÜ SAT", score=-36.9):
    return CompositeSignal(
        verdict=verdict,
        confidence=75.0,
        final_score=score,
        color="red",
        emoji="🔴",
        raw_verdict="SAT",
        bars_held=15,
        data_status="GECERLI",
    )


def test_ac01_fresh_sell_stays_sell_up_to_three_closed_bars_daily_and_weekly():
    """AC01 — 1, 2 ve 3. kapanmış mumlarda SAT taze kalır; tarih ve Decimal fiyat özetlenir."""
    frame = _closed_frame([100, 95, 90], rsi_last=40.0)
    sig = _sat_signal("SAT", -22.0)

    for tf, unit in (("1d", "gün"), ("1wk", "hafta")):
        for bars_in_sell in (1, 2, 3):
            origin = sp.SellOrigin(
                date=date(2026, 11, 5),
                price=Decimal("76088"),
                bars_in_sell=bars_in_sell,
                elapsed_bars=bars_in_sell - 1,
                timeframe=tf,
                truncated=False,
            )
            pres = sp.build_signal_presentation(sig, frame, tf, sell_origin=origin)
            assert pres.is_fresh_sell is True
            assert pres.is_cooled_sell is False
            assert pres.display_verdict == "SAT"
            assert pres.sell_origin is origin
            assert isinstance(pres.sell_origin.price, Decimal)
            assert "$76,088.00" in pres.exit_summary
            assert "05.11.2026" in pres.exit_summary
            if bars_in_sell > 1:
                assert f"({bars_in_sell - 1} {unit} önce)" in pres.exit_summary


def test_ac02_cooled_sell_becomes_nakitte_bekle_after_three_bars_and_handles_truncation():
    """AC02 — 4+ kapanmış mumda pozisyondan bağımsız NAKİTTE BEKLE döner; sınırda sahte tarih uydurmaz."""
    sig_params = inspect.signature(sp.build_signal_presentation).parameters
    assert "position" not in sig_params
    assert "positions" not in sig_params

    frame = _closed_frame([100, 90, 80, 52.853], rsi_last=32.0)
    sig = _sat_signal("GÜÇLÜ SAT", -36.9)

    for tf, bars, unit in (("1d", 29, "gün"), ("1wk", 4, "hafta")):
        origin = sp.SellOrigin(
            date=date(2026, 11, 5),
            price=Decimal("76088"),
            bars_in_sell=bars,
            elapsed_bars=bars - 1,
            timeframe=tf,
            truncated=False,
        )
        pres = sp.build_signal_presentation(sig, frame, tf, sell_origin=origin)
        assert pres.is_cooled_sell is True
        assert pres.is_fresh_sell is False
        assert pres.display_verdict == "NAKİTTE BEKLE"
        assert pres.raw_signal_verdict == "GÜÇLÜ SAT"
        assert "05.11.2026" in pres.exit_summary
        assert "$76,088.00" in pres.exit_summary
        assert f"({bars - 1} {unit} önce)" in pres.exit_summary
        assert "yeni alım sinyali yok" in pres.exit_summary

    for tf, cap, unit in (("1d", 180, "gün"), ("1wk", 52, "hafta")):
        truncated_origin = sp.SellOrigin(
            date=date(2026, 1, 1),
            price=Decimal("99000"),
            bars_in_sell=cap + 1,
            elapsed_bars=cap,
            timeframe=tf,
            truncated=True,
        )
        pres = sp.build_signal_presentation(sig, frame, tf, sell_origin=truncated_origin)
        assert pres.is_cooled_sell is True
        assert pres.display_verdict == "NAKİTTE BEKLE"
        assert f"{cap}+ {unit} önce" in pres.exit_summary
        assert "01.01.2026" not in pres.exit_summary
        assert "$99,000" not in pres.exit_summary


def test_ac03_find_sell_origin_matches_v1_engine_beyond_stability_lookback_daily_and_weekly():
    """AC03 — STABILITY_LOOKBACK (15) ötesindeki SAT serisinde ilk çıkış mumu 1d ve 1wk'de birebir bulunur."""
    from config import DecisionEngineConfig as cfg
    from signal_engine import _compute_bar_score

    raw = make_ohlcv(seed=42, segments=[(160, 0.004), (80, -0.008)])
    daily_df, _ = process_data(raw, "TEST")
    daily_df.index = pd.date_range("2025-01-01", periods=len(daily_df), freq="D", tz="UTC")

    weekly_df = daily_df.copy()
    weekly_df.index = pd.date_range("2021-01-03", periods=len(weekly_df), freq="W", tz="UTC")

    for tf, df in (("1d", daily_df), ("1wk", weekly_df)):
        sig = generate_stable_signal(df, tf, data_is_closed=True, include_ml=False)
        assert "SAT" in sig.verdict

        origin = sp.find_sell_origin(df, tf)
        assert origin is not None
        assert origin.bars_in_sell > cfg.STABILITY_LOOKBACK
        assert origin.truncated is False
        assert isinstance(origin.price, Decimal)

        # Bağımsız doğrulama: replay_stable_state ile son SAT serisinin başlangıcı
        scored_all = [_compute_bar_score(df.iloc[: p + 1], tf, include_ml=False) for p in range(len(df))]
        signals = []
        for pos in range(len(df)):
            if pos + 1 < 55:
                signals.append(0)
                continue
            lookback = min(cfg.STABILITY_LOOKBACK, (pos + 1) - 50)
            machine, _, _ = replay_stable_state(scored_all[pos - lookback + 1 : pos + 1], cfg)
            signals.append(machine.signal)

        expected_origin = len(df) - 1
        assert signals[expected_origin] == -1
        while expected_origin > 0 and signals[expected_origin - 1] == -1:
            expected_origin -= 1

        assert origin.date == df.index[expected_origin].date()
        assert origin.price == Decimal(str(df["Close"].iloc[expected_origin]))
        assert origin.bars_in_sell == len(df) - expected_origin


def test_ac04_oversold_note_strictly_below_25_regardless_of_signal_and_absent_at_25_or_invalid():
    """AC04 — RSI < 25 iken sinyal yönünden bağımsız aşırı satım notu üretilir; >= 25 ve NaN'da üretilmez."""
    for tf in ("1d", "1wk"):
        for rsi_val, expected_label in ((18.0, "18,0"), (24.99, "25,0")):
            frame = _closed_frame([100, 90, 80], rsi_last=rsi_val)
            for verdict, origin in (
                ("GÜÇLÜ SAT", sp.SellOrigin(date(2026, 11, 5), Decimal("100"), 10, 9, tf)),
                ("SAT", sp.SellOrigin(date(2026, 11, 5), Decimal("100"), 1, 0, tf)),
                ("BEKLE", None),
            ):
                sig = CompositeSignal(verdict=verdict, confidence=70.0, final_score=-20.0, data_status="GECERLI")
                pres = sp.build_signal_presentation(sig, frame, tf, sell_origin=origin)
                assert isinstance(pres.rsi, Decimal)
                assert pres.oversold_note is not None
                assert f"RSI {expected_label}" in pres.oversold_note
                assert "kısa vadede tepki yükselişi sık görülür; bu bir alım sinyali değildir" in pres.oversold_note.lower()

        for boundary_rsi in (25.0, 25.01, 50.0, float("nan")):
            frame = _closed_frame([100, 90, 80], rsi_last=boundary_rsi)
            sig = _sat_signal()
            pres = sp.build_signal_presentation(
                sig,
                frame,
                tf,
                sell_origin=sp.SellOrigin(date(2026, 11, 5), Decimal("100"), 5, 4, tf),
            )
            assert pres.oversold_note is None

        no_rsi_frame = _closed_frame([100, 90, 80], rsi_last=None)
        pres = sp.build_signal_presentation(_sat_signal(), no_rsi_frame, tf)
        assert pres.oversold_note is None


def test_ac05_4h_untouched_invalid_data_never_fabricates_and_signal_verdict_unchanged():
    """AC05 — 4h periyodu ve geçersiz veride soğuma/not üretilmez; motor kararı değişmez."""
    frame = _closed_frame([100, 90, 80, 70, 60], rsi_last=15.0)
    sig = _sat_signal("GÜÇLÜ SAT", -40.0)

    pres_4h = sp.build_signal_presentation(
        sig,
        frame,
        "4h",
        sell_origin=sp.SellOrigin(date(2026, 11, 5), Decimal("100"), 10, 9, "1d"),
    )
    assert pres_4h.is_cooled_sell is False
    assert pres_4h.display_verdict == "GÜÇLÜ SAT"
    assert pres_4h.oversold_note is None

    for status in ("ESKI_VERI", "BILESEN_HAZIR_DEGIL", "VERI_YOK"):
        bad_sig = CompositeSignal(verdict="SAT", data_status=status)
        pres_bad = sp.build_signal_presentation(bad_sig, frame, "1d")
        assert pres_bad.is_cooled_sell is False
        assert pres_bad.oversold_note is None
        assert pres_bad.exit_summary is None

    pres_none = sp.build_signal_presentation(sig, None, "1d")
    assert pres_none.is_cooled_sell is False
    assert pres_none.oversold_note is None

    # Kural motorunun (decide_action) ve Signal nesnesinin dokunulmadığını doğrula
    assert sig.verdict == "GÜÇLÜ SAT"
    decision = decide_action(Signal.SELL, Position.flat())
    assert decision.reason == "POZISYON_YOK"


def test_ac06_app_renders_cooled_sell_independent_of_open_position_and_shows_oversold_note_daily_and_weekly(
    store, monkeypatch
):
    """AC06 — Unutulmuş açık pozisyon varken 1d ve 1wk ekranda NAKİTTE BEKLE, çıkış özeti ve RSI<25 notu görünür."""
    import data_fetchers
    from app_helpers import make_app, texts

    raw = make_ohlcv(seed=42, segments=[(160, 0.004), (80, -0.008)])
    base_df, _ = process_data(raw, "TEST")
    daily_df = _fresh_daily(base_df)
    weekly_df = _weekly_with_open_bar(base_df)

    # Günlük ve haftalıkta soğumuş SAT + RSI < 25 doğrulaması
    daily_origin = sp.find_sell_origin(daily_df, "1d")
    weekly_origin = sp.find_sell_origin(weekly_df.iloc[:-1], "1wk")
    assert daily_origin is not None and daily_origin.bars_in_sell > sp.COOLDOWN_BARS
    assert weekly_origin is not None and weekly_origin.bars_in_sell > sp.COOLDOWN_BARS
    assert Decimal(str(daily_df["RSI"].iloc[-1])) < Decimal("25")

    # Tema kartlarını doğrudan kontrol et
    cooled_pres = sp.build_signal_presentation(_sat_signal(), daily_df, "1d", sell_origin=daily_origin)
    v_html = theme.verdict_card(_sat_signal(), presentation=cooled_pres)
    c_html = theme.cooled_exit_card(cooled_pres)
    s_html = theme.sidebar_signal("Günlük", _sat_signal(), presentation=cooled_pres)
    assert "NAKİTTE BEKLE" in v_html and "GÜÇLÜ SAT" not in v_html
    assert "ÇIKIŞ ÖNCEDEN VERİLDİ" in c_html and sp.format_price(daily_origin.price) in c_html
    assert "NAKİTTE BEKLE" in s_html

    # Depoda unutulmuş aktif açık pozisyon kur (soğuma buna bağlı olmamalı)
    store.write_doc(store.ASSETS_KEY, {"Bitcoin (BTC)": "BTC-USD"})
    store.write_doc(
        store.PORTFOLIO_KEY,
        {
            "balance": 0.0,
            "positions": [
                {
                    "id": "forgotten-1",
                    "Coin": "Bitcoin (BTC)",
                    "Symbol": "BTC-USD",
                    "Status": "ACTIVE",
                    "V1Verified": True,
                    "Adet": 0.1,
                    "Giriş": 80000.0,
                    "Stop": 70000.0,
                    "Gerçekleşme Zamanı": "2026-08-21T00:00:00+00:00",
                }
            ],
        },
    )

    at = make_app(monkeypatch, daily_df)
    monkeypatch.setattr(
        data_fetchers,
        "get_market_data",
        lambda src, sym, tf: (weekly_df, "Binance") if tf == "1wk" else (daily_df, "Binance"),
    )

    # 1) Günlük (1d) görünüm
    at = at.run()
    assert not at.exception
    at = next(sb for sb in at.selectbox if sb.label == "Periyot:").set_value("1d").run()
    assert not at.exception
    daily_screen = texts(at)
    assert "NAKİTTE BEKLE" in daily_screen
    assert "POZİSYONDAN ÇIK / UZAK DUR" not in daily_screen
    assert sp.format_price(daily_origin.price) in daily_screen
    assert daily_origin.date.strftime("%d.%m.%Y") in daily_screen
    assert "kısa vadede tepki yükselişi sık görülür; bu bir alım sinyali değildir" in daily_screen.lower()

    # 2) Haftalık (1wk) görünüm
    at = next(sb for sb in at.selectbox if sb.label == "Periyot:").set_value("1wk").run()
    assert not at.exception
    weekly_screen = texts(at)
    assert "NAKİTTE BEKLE" in weekly_screen
    assert "POZİSYONDAN ÇIK / UZAK DUR" not in weekly_screen
    assert sp.format_price(weekly_origin.price) in weekly_screen
    assert weekly_origin.date.strftime("%d.%m.%Y") in weekly_screen
    assert "kısa vadede tepki yükselişi sık görülür; bu bir alım sinyali değildir" in weekly_screen.lower()

