# Spec: 0027 — Sanal Takipte Standart Miktar Adımı ve Kalıcı Tahmin Karnesi

> Şablon: [TEMPLATE.md](TEMPLATE.md). Rol: Analist/Developer. Revizyon 1 (2026-12-20).
> Durum: **TASLAK.** Kaynak: Takım Yöneticisi kararı (2026-12-20): "her varlık için tek tek değer girilmez,
> standart bir değer ata hepsine; 1000 dolar yatır hepsine" ve karne için "Veritabanı + günlük iş".

## Intent
İleri dönem sanal takip 4 Ekim'den beri her gün kararları kaydediyor ama 18 varlıkta "miktar adımı" girilmediği için
hiç sanal işlem hesaplanmadı; kullanıcı her varlığa tek tek ayar girmek istemiyor. AI Tahmin Karnesi de üç ayda tek
bir olgunlaşmış tahmin üretmedi: tahminler yayında her yeniden başlatmada silinen yerel bir dosyaya yazılıyor ve yalnız
ekran açıkken kaydediliyor. Başarı: miktar adımı girilmemiş her varlık standart değerle sanal işlem yapar (işlem tutarı
1000); tahmin karnesi kalıcı depoda, ekran kapalıyken de her gün birikir ve puanlanır.

## Requirements
- **R01 — Standart miktar adımı:** Sanal takipte miktar adımı girilmemiş varlık için standart adım
  `ForwardConfig.DEFAULT_QUANTITY_STEP = 0.00000001` kullanılır; işlem tutarı girilmemişse mevcut varsayılan 1000
  (`trade_settings.DEFAULT_NOTIONAL`). Elle girilmiş adım her zaman önceliklidir. Kaydın varsayımlarında adım
  "0.00000001 (standart)" diye yazılır; "miktar adımı/varsayımlar eksik" notu artık çıkmaz.
- **R02 — Kalıcı karne:** AI tahmin kayıtları yerel dosya yerine kayıt deposunda (`storage`, `docs/storage.md`)
  sembol + periyot başına bir belgede tutulur (`predictions|<sembol>|<periyot>`). Depo okunamazsa ekran çökmez, karne
  boş görünür. Varsa eski yerel dosyadaki kayıtlar ilk okumada depoya taşınır.
- **R03 — Günlük tahmin:** Günlük takip işi her varlık için günlük (`1d`) AI tahminini üretip karneye kaydeder ve
  önceki tahminleri gerçekleşen kapanışlarla puanlar; ekrandaki karne ile aynı belgeyi kullanır.
- **R04 — Gereksiz yazma yok:** Puanlama yalnız bir kaydın içeriği değiştiyse depoya yazar.

## Constraints
- Para/yüzde `Decimal` (adım `Decimal`). Testler ağa çıkmaz.
- Tahmin üretimi başarısız olursa takip işi durmaz; not yazılır.
- **Kapsam dışı:** Tek varlık backtest'i ve portföy testindeki adım davranışı (orada boş adım "bilinmiyor" kalır);
  karar kuralı değişince sanal takip sayacının sıfırlanması (sürüm başına kanıt, spec 0005); `NVDAUSD` / `EURUSD=X`
  sembol düzeltmeleri.

## Context
- İlgili modüller: `forward_runner`, `prediction_tracker`, `config`, `storage`, `ml_models`.
- Terimler: **Standart adım** — miktar adımı girilmemiş varlıkta sanal takipte kullanılan en küçük alım birimi.
  **Olgunlaşmış tahmin** — ufku (15 mum) dolmuş ve puanlanmış tahmin.
- Bağımlılıklar: 0005 (sanal takip), 0013 (adım/tutar uyarısı).

## Acceptance Criteria
- [ ] AC01: Adımı girilmemiş varlıkta takip işi sanal işlem hesaplar ve "varsayımlar eksik" notu yazmaz.
- [ ] AC02: Elle girilmiş adım standart adımın önüne geçer.
- [ ] AC03: Kaydın varsayımlarında standart adım "(standart)" etiketiyle görünür.
- [ ] AC04: Tahmin kaydı kayıt deposuna yazılır ve yeni bir süreçte (dosya olmadan) okunur.
- [ ] AC05: Depo okunamazsa karne fonksiyonları hata yükseltmez, boş liste döner.
- [ ] AC06: Ufku dolan tahmin puanlanır (yön isabeti, sapma) ve depoda kalıcıdır.
- [ ] AC07: Puanlamada değişiklik yoksa depoya yazılmaz.
- [ ] AC08: Takip işi her varlık için `1d` tahminini karneye kaydeder; tahmin hatası işi durdurmaz.
- [ ] AC09: Eski yerel dosyadaki kayıtlar depoya taşınır.

## Definition of Done
- [ ] Tüm kabul kriterleri test/kanıtla karşılandı.
- [ ] Her kriter bir pytest testi (docs/testing.md).
- [ ] Yeşil test pipeline (pytest).
- [ ] Para/yüzde alanları `Decimal`; kullanıcıya teknik hata / traceback sızmıyor.

---

## SCORECARD
| Metrik | Değer |
|--------|-------|
| Spec revizyon sayısı | 1 |
| Düzeltme turu sayısı | 0 |
| Bulgu gerçek/gürültü oranı | – |
| Regresyon sayısı | 0 |
| Kaçan hata | 0 |
