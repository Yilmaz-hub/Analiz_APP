# Spec: 0025 — Eski SAT Soğuma Sunumu ve Aşırı Satım Notu

> Şablon: [TEMPLATE.md](../TEMPLATE.md). Rol: Analist/Developer.
> Durum: **KAPANDI** (PR #41, squash-merge `main` @ `18b04ba`, 2026-12-04; izole QA kararı: KABUL). Kaynak: `AL_SAT.md` incelemesi + Takım Yöneticisi onayı (2026-12-04, Öneri 1 Seçenek A + Öneri 2, günlük ve haftalık).

## Intent
Günlük (`1d`) ve haftalık (`1wk`) ekranlarda haftalar önce verilmiş bir `SAT` / `GÜÇLÜ SAT` sinyali yeni bir satış alarmı gibi görünmesin; pozisyon kayıtlarına bağımlı olmadan (unutulmuş açık pozisyonlardan etkilenmeden) 3 kapanmış mumluk taze çıkış penceresi dolunca sakin bir **`NAKİTTE BEKLE`** sunumuna geçip ilk çıkış tarihini ve kapanış fiyatını göstersin. Ayrıca `RSI < 25` iken kısa vadeli tepki yükselişinin sık görüldüğünü ancak bunun alım sinyali olmadığını belirten net bir aşırı satım notu gösterilsin. Sinyal kuralının kendisine, backtest'e ve sanal takibe dokunulmaz.

## Requirements
- **R01 — Eski SAT Soğuması (Pozisyondan Bağımsız, `1d` ve `1wk`):**
  - Kesintisiz `SAT` / `GÜÇLÜ SAT` serisinin ilk **3** kapanmış mumunda (`bars_in_sell <= 3`) sinyal **taze çıkış** olarak kalır ve karttaki `SAT` / `GÜÇLÜ SAT` etiketi ile çıkış uyarısı korunur (bilinen çıkış tarihi ve kapanış fiyatı ayrıca gösterilir).
  - **4. kapanmış mumdan itibaren** (`bars_in_sell > 3`), portföydeki açık/unutulmuş pozisyon kayıtlarından tamamen bağımsız olarak sunum **`NAKİTTE BEKLE`** (nötr renk) olur ve çıkış sinyali özetini gösterir (çıkış tarihi/haftası, kapanış fiyatı, geçen gün/hafta sayısı ve "yeni alım sinyali yok" bilgisi).
  - Geriye dönük arama sınırı içinde (`1d`: 180 kapanmış gün, `1wk`: 52 kapanmış hafta) serinin başlangıcına ulaşılamazsa uydurma tarih/fiyat yazılmaz; `<geçen>+ gün/hafta önce` biçiminde dürüst bilgi verilir.
- **R02 — Aşırı Satım Notu (`RSI < 25`, `1d` ve `1wk`):**
  - `1d` veya `1wk` son kapanmış mumda `RSI < 25` ise sinyal yönünden bağımsız olarak (`SAT`, `NAKİTTE BEKLE`, `BEKLE`, `AL`) aşırı satım notu gösterilir: *"Aşırı satım (RSI <değer>): Kısa vadede tepki yükselişi sık görülür; bu bir alım sinyali değildir."*
  - `RSI >= 25` olduğunda veya RSI/veri eksik ya da geçersizken not gösterilmez.
- **R03 — Ekran Tutarlılığı ve Güvenli Sınırlar:**
  - `1d` ve `1wk` için karar kartı, çıkış özeti kartı, sol yan paneldeki sinyal bloğu ve Zaman Dilimleri Özeti aynı sunum kararını gösterir.
  - `4h` periyodu, Piyasa Tarayıcı (`scanner.py`), `CompositeSignal.verdict` / `SignalStateMachine`, `signal_rules.py`, kişisel pozisyon eylem motoru (`trade_decisions.py`), backtest ve sanal takip (`forward_tracker.py`) değişmeden kalır.
  - Veri durumu `"GECERLI"` değilse veya kapanmış mumlar yoksa soğuma ya da aşırı satım notu uydurulmaz.

## Constraints
- Para ve RSI değerleri `decimal.Decimal` ile işlenir ve biçimlenir; `float` aritmetiği/biçimlemesi kullanılmaz (`docs/conventions.md`).
- Saf sunum mantığı `streamlit` içermeyen `signal_presentation.py` modülünde tutulur; görsel kartlar `theme.py`'de üretilir; `app.py` akışı bağlar ve CRLF satır sonunu korur (`docs/frontend.md`).
- **Kapsam dışı:** `AL_SAT.md` Öneri 3 (`GÜÇLÜ` etiketinin kaldırılması/yeniden tanımlanması), Öneri 4 (ayrı toplama modülü), `4h` periyodu, Piyasa Tarayıcı (`scanner.py`), `SignalStateMachine` / `signal_rules.py` / `trade_decisions.py` karar kuralları, backtest ve sanal takip.

## Context
- İlgili modül(ler): `signal_presentation.py` (yeni saf modül), `theme.py`, `app.py`, `signal_engine.py` (salt okunur kullanım).
- Terimler:
  - **Taze SAT (`is_fresh_sell`):** Kesintisiz `SAT`/`GÜÇLÜ SAT` serisinin ilk 3 kapanmış mumu (`bars_in_sell <= 3`).
  - **Soğumuş SAT (`is_cooled_sell`):** Kesintisiz `SAT`/`GÜÇLÜ SAT` serisinin 4. kapanmış mumu ve sonrası (`bars_in_sell > 3`); ekranda `NAKİTTE BEKLE` olarak sunulur.
  - **Çıkış başlangıcı (`SellOrigin`):** Kesintisiz `SAT` serisinin başladığı ilk kapanmış mumun tarihi, kapanış fiyatı ve geçen mum sayısı.
- Bağımlılıklar / ilgili spec'ler: `0022` (Varlığa göre sinyal kuralı), `0003` (Veri doğrulama / uydurma veri yasağı).

## Acceptance Criteria
> Her satır **tek başına test edilebilir** olmalı (bkz. docs/testing.md).
- [x] **AC01 — Taze SAT (`1d` ve `1wk`):** Kesintisiz `SAT` serisinin 1., 2. ve 3. kapanmış mumlarında sunum `SAT`/`GÜÇLÜ SAT` olarak kalır; ilk çıkış tarihi ve `Decimal` kapanış fiyatı özetlenir.
- [x] **AC02 — Soğumuş SAT (`1d` ve `1wk`) ve Kesme Sınırı:** 4. kapanmış mumdan itibaren portföy pozisyonundan bağımsız olarak `NAKİTTE BEKLE` döner; çıkış tarihi/haftası, biçimlenmiş `Decimal` kapanış fiyatı ve geçen süre gösterilir. Arama sınırına takılırsa (`truncated=True`) uydurma tarih yazılmaz, `N+ gün/hafta önce` gösterilir.
- [x] **AC03 — Gerçek Motor ile 15+ Bar Geriye Dönük Çıkış Tespiti:** `STABILITY_LOOKBACK` (15 bar) ötesine uzanan `1d` ve `1wk` düşüş serilerinde `find_sell_origin`, `replay_stable_state` ile birebir aynı ilk çıkış mumunu, doğru tarihi ve `Decimal` kapanış fiyatını bulur.
- [x] **AC04 — Aşırı Satım Notu (`RSI < 25`):** `1d` ve `1wk` kapanmış mumda `RSI < 25` (`Decimal`) iken sinyal yönünden bağımsız (`SAT`, `NAKİTTE BEKLE`, `BEKLE`) aşırı satım notu üretilir; `RSI >= 25`, `NaN` veya eksik sütunda not üretilmez.
- [x] **AC05 — Kapsam Sınırı ve Doğrulanmamış Veri:** `4h` periyodunda, `data_status != "GECERLI"` durumunda veya veri yokken soğuma ve aşırı satım notu üretilmez; `CompositeSignal.verdict` ve işlem karar motoru değişmez.
- [x] **AC06 — Ekran Entegrasyonu (`AppTest`, `1d` ve `1wk`):** Portföyde unutulmuş açık pozisyon varken soğumuş `SAT` ve `RSI < 25` durumunda hem günlük hem haftalık görünümde karar kartı, yan panel ve zaman dilimi özeti `NAKİTTE BEKLE`, çıkış özeti ve aşırı satım notunu hatasız gösterir.

## Definition of Done
- [x] Tüm kabul kriterleri test/kanıtla karşılandı.
- [x] Her kriter bir pytest testi (`tests/test_signal_presentation.py`).
- [x] Yeşil test pipeline (`pytest tests/ -v`).
- [x] Para/RSI alanları `Decimal`; kullanıcıya teknik hata / traceback sızmıyor.
- [x] `app.py` CRLF satır sonu korundu.
- [x] PR şablonu dolduruldu, squash-merge (docs/git.md).

---

## SCORECARD
| Metrik | Değer |
|--------|-------|
| Spec revizyon sayısı | 0 |
| Düzeltme turu sayısı | 0 |
| Bulgu gerçek/gürültü oranı | 0/3 (3 küçük not, engelleyici yok) |
| Regresyon sayısı | 0 |
| Kaçan hata | 0 |

