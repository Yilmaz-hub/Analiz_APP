"""Sinyal sunum katmanı: eski SAT soğuması ve aşırı satım notu (spec 0025).

Saf sunum modülüdür (`streamlit` içermez); `CompositeSignal.verdict`, karar motoru,
backtest ve sanal takip kurallarına dokunmaz. Tüm fiyat ve RSI değerleri `Decimal`
ile işlenir ve biçimlenir.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from config import DecisionEngineConfig
from signal_engine import (
    _BoundedCache,
    _cached_bar_score,
    _frame_fingerprint,
    _weights_fingerprint,
    replay_stable_state,
)

COOLDOWN_BARS = 3
PRESENTATION_TIMEFRAMES = frozenset({"1d", "1wk"})
OVERSOLD_RSI_THRESHOLD = Decimal("25")
MAX_SELL_ORIGIN_LOOKBACK = {"1d": 180, "1wk": 52}
COOLED_SELL_VERDICT = "NAKİTTE BEKLE"
OVERSOLD_NOTE_BODY = "Kısa vadede tepki yükselişi sık görülür; bu bir alım sinyali değildir."

_sell_origin_cache = _BoundedCache(maxsize=256)


@dataclass(frozen=True)
class SellOrigin:
    date: date
    price: Decimal
    bars_in_sell: int
    elapsed_bars: int
    timeframe: str
    truncated: bool = False


@dataclass(frozen=True)
class SignalPresentation:
    display_verdict: str
    raw_signal_verdict: str
    is_cooled_sell: bool
    is_fresh_sell: bool
    sell_origin: SellOrigin | None
    exit_summary: str | None
    chip_text: str | None
    rsi: Decimal | None
    oversold_note: str | None


def closed_bars_for_signal(df, timeframe: str, *, validated_closed=None):
    """Yalnız kapanmış mumları döndürür; desteklenmeyen periyotlar için None."""
    if timeframe not in PRESENTATION_TIMEFRAMES:
        return None
    if timeframe == "1d" and validated_closed is not None:
        return validated_closed
    if df is None or getattr(df, "empty", True):
        return None
    if DecisionEngineConfig.DROP_UNCLOSED_CANDLE and len(df) > 1:
        return df.iloc[:-1]
    return df


def _to_decimal(raw) -> Decimal | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = raw if isinstance(raw, Decimal) else Decimal(str(raw))
    except (InvalidOperation, ValueError, TypeError):
        return None
    return value if value.is_finite() else None


def format_price(price: Decimal) -> str:
    """`Decimal` fiyatı enstrüman ölçeğine göre `$` önekiyle biçimler."""
    quantum = Decimal("0.01") if abs(price) >= Decimal("10") else Decimal("0.0001")
    quantized = price.quantize(quantum, rounding=ROUND_HALF_UP)
    return f"${quantized:,f}"


def format_rsi(rsi: Decimal) -> str:
    """`Decimal` RSI değerini tek ondalık ve Türkçe virgül ile biçimler."""
    quantized = rsi.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return format(quantized, "f").replace(".", ",")


def oversold_note_for_rsi(rsi: Decimal | None) -> str | None:
    """`RSI < 25` ise aşırı satım notu döndürür; aksi halde None."""
    if rsi is None or not (rsi < OVERSOLD_RSI_THRESHOLD):
        return None
    return f"Aşırı satım (RSI {format_rsi(rsi)}): {OVERSOLD_NOTE_BODY}"


def _default_sell_checker(closed_df, timeframe: str, *, weights=None, strict_components: bool = False):
    cfg = DecisionEngineConfig
    local_scores: dict[int, dict | None] = {}

    def score_at(pos: int):
        if pos not in local_scores:
            local_scores[pos] = _cached_bar_score(
                closed_df.iloc[: pos + 1],
                timeframe,
                include_ml=False,
                weights=weights,
            )
        return local_scores[pos]

    def is_sell_at(pos: int) -> bool | None:
        if pos + 1 < 55:
            return None
        lookback = min(cfg.STABILITY_LOOKBACK, (pos + 1) - 50)
        scored = [score_at(p) for p in range(pos - lookback + 1, pos + 1)]
        final_bar = scored[-1]
        if final_bar is None:
            return False
        if strict_components and final_bar.get("unavailable"):
            return False
        machine, _, _ = replay_stable_state(scored, cfg)
        return machine.signal == -1

    return is_sell_at


def find_sell_origin(
    closed_df,
    timeframe: str,
    *,
    weights=None,
    strict_components: bool = False,
    max_lookback: int | None = None,
    decision_fn=None,
) -> SellOrigin | None:
    """Kesintisiz SAT serisinin ilk çıkış mumunu geriye doğru bularak döndürür."""
    if timeframe not in PRESENTATION_TIMEFRAMES or closed_df is None or len(closed_df) == 0:
        return None

    limit = max_lookback if max_lookback is not None else MAX_SELL_ORIGIN_LOOKBACK[timeframe]
    cache_key = None
    if decision_fn is None:
        try:
            last_close = _to_decimal(closed_df["Close"].iloc[-1])
            close_key = str(last_close.quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP)) if last_close is not None else None
            cache_key = (
                timeframe,
                str(closed_df.index[-1]),
                close_key,
                len(closed_df),
                _weights_fingerprint(weights),
                _frame_fingerprint(closed_df),
                strict_components,
                limit,
            )
        except Exception:
            cache_key = None
        if cache_key is not None:
            cached = _sell_origin_cache.get(cache_key)
            if cached is not None:
                return None if cached is False else cached

    checker = decision_fn if decision_fn is not None else _default_sell_checker(
        closed_df, timeframe, weights=weights, strict_components=strict_components
    )

    last_idx = len(closed_df) - 1
    if checker(last_idx) is not True:
        if cache_key is not None:
            _sell_origin_cache.set(cache_key, False)
        return None

    stop_pos = max(0, last_idx - limit)
    origin_pos = last_idx
    truncated = False

    for pos in range(last_idx - 1, stop_pos - 1, -1):
        is_sell = checker(pos)
        if is_sell is None:
            truncated = True
            break
        if not is_sell:
            break
        origin_pos = pos
        if pos == stop_pos:
            truncated = True

    origin_ts = closed_df.index[origin_pos]
    origin_date = origin_ts.date() if hasattr(origin_ts, "date") else origin_ts
    origin_price = _to_decimal(closed_df["Close"].iloc[origin_pos])
    if origin_price is None:
        return None

    bars_in_sell = last_idx - origin_pos + 1
    result = SellOrigin(
        date=origin_date,
        price=origin_price,
        bars_in_sell=bars_in_sell,
        elapsed_bars=bars_in_sell - 1,
        timeframe=timeframe,
        truncated=truncated,
    )
    if cache_key is not None:
        _sell_origin_cache.set(cache_key, result)
    return result


def build_signal_presentation(
    signal,
    closed_df,
    timeframe: str,
    *,
    weights=None,
    strict_components: bool = False,
    sell_origin: SellOrigin | None = None,
) -> SignalPresentation:
    """Doğrulanmış `1d`/`1wk` sinyal için soğuma sunumu ve RSI<25 aşırı satım notu üretir."""
    raw_verdict = getattr(signal, "verdict", "BEKLE")
    if (
        timeframe not in PRESENTATION_TIMEFRAMES
        or getattr(signal, "data_status", "GECERLI") != "GECERLI"
        or closed_df is None
        or len(closed_df) == 0
    ):
        return SignalPresentation(
            display_verdict=raw_verdict,
            raw_signal_verdict=raw_verdict,
            is_cooled_sell=False,
            is_fresh_sell=False,
            sell_origin=None,
            exit_summary=None,
            chip_text=None,
            rsi=None,
            oversold_note=None,
        )

    rsi = _to_decimal(closed_df["RSI"].iloc[-1]) if "RSI" in closed_df.columns else None
    oversold_note = oversold_note_for_rsi(rsi)

    if "SAT" not in raw_verdict:
        return SignalPresentation(
            display_verdict=raw_verdict,
            raw_signal_verdict=raw_verdict,
            is_cooled_sell=False,
            is_fresh_sell=False,
            sell_origin=None,
            exit_summary=None,
            chip_text=None,
            rsi=rsi,
            oversold_note=oversold_note,
        )

    origin = (
        sell_origin
        if sell_origin is not None
        else find_sell_origin(closed_df, timeframe, weights=weights, strict_components=strict_components)
    )
    unit = "gün" if timeframe == "1d" else "hafta"

    if origin is not None and origin.bars_in_sell > COOLDOWN_BARS:
        if origin.truncated:
            exit_summary = f"Çıkış sinyali {origin.elapsed_bars}+ {unit} önce verildi; yeni alım sinyali yok."
            chip_text = f"Çıkış {origin.elapsed_bars}+ {unit} önce · yeni alım yok"
        else:
            date_str = origin.date.strftime("%d.%m.%Y")
            when_phrase = f"{date_str} tarihinde" if timeframe == "1d" else f"{date_str} haftasında"
            exit_summary = (
                f"Çıkış sinyali {when_phrase} {format_price(origin.price)} kapanışında verildi "
                f"({origin.elapsed_bars} {unit} önce); yeni alım sinyali yok."
            )
            chip_text = f"Çıkış {origin.elapsed_bars} {unit} önce · yeni alım yok"

        return SignalPresentation(
            display_verdict=COOLED_SELL_VERDICT,
            raw_signal_verdict=raw_verdict,
            is_cooled_sell=True,
            is_fresh_sell=False,
            sell_origin=origin,
            exit_summary=exit_summary,
            chip_text=chip_text,
            rsi=rsi,
            oversold_note=oversold_note,
        )

    exit_summary = None
    if origin is not None and not origin.truncated:
        date_str = origin.date.strftime("%d.%m.%Y")
        when_phrase = f"{date_str} tarihinde" if timeframe == "1d" else f"{date_str} haftasında"
        if origin.elapsed_bars == 0:
            exit_summary = f"Taze çıkış sinyali — {when_phrase} {format_price(origin.price)} kapanışında verildi."
        else:
            exit_summary = (
                f"Taze çıkış sinyali — {when_phrase} {format_price(origin.price)} kapanışında verildi "
                f"({origin.elapsed_bars} {unit} önce)."
            )

    return SignalPresentation(
        display_verdict=raw_verdict,
        raw_signal_verdict=raw_verdict,
        is_cooled_sell=False,
        is_fresh_sell=True,
        sell_origin=origin,
        exit_summary=exit_summary,
        chip_text=None,
        rsi=rsi,
        oversold_note=oversold_note,
    )

