# Spec: 0028 — Sanal Takipte "Zamanında" Sayılma Süresi 12 Saat

> Şablon: [TEMPLATE.md](TEMPLATE.md). Rol: Analist/Developer. Revizyon 1 (2026-12-21).
> Durum: **TASLAK.** Kaynak: Takım Yöneticisi onayı (2026-12-21, "Onaylandı"). Spec 0005 Q07'deki 2 saatlik
> süreyi değiştirir.

## Intent
İleri dönem sanal takip yalnız mumun kullanılabilir olmasından sonraki 2 saat içinde verilen kararı "zamanında"
sayıyor. GitHub zamanlanmış işi değişken gecikiyor (4 Ekim – 20 Aralık, 78 gün: günün ilk
çalışması 25 gün 02:00 UTC'ye kadar, 72 gün 12:00 UTC'ye kadar başladı; medyan ~04:10). Bu yüzden kripto kararlarının çoğu
"sonradan oluşturuldu" sayıldı: 78 günlük takipte sayaç 20/90'da kaldı ve kapanmış işlem sayacı pratikte hiç
artamıyor. Karar yalnız kapanmış mumdan hesaplandığı için birkaç saatlik gecikme kararı değiştirmez. Başarı: GitHub
gecikmesi yüzünden günler ve işlemler kaybolmaz; mevcut birikim geriye dönük düzelir.

## Requirements
- **R01:** `ForwardConfig.ON_TIME_HOURS` 2'den 12'ye çıkar.
- **R02:** Kayıt okunurken zamanında bayrağı kayıtlı bayrak **ya da** bugünkü kurala göre (`evaluated_at` ≤
  kullanılabilir an + 12 saat) hesaplanır; eski kayıtlar veri tabanında değiştirilmeden yeni süreden yararlanır.

## Constraints
- Kayıtlar yeniden yazılmaz; yalnız okuma yorumlanır. Hızlandırılmış (tatbikat) kayıtlar yine sayılmaz.
- **Kapsam dışı:** GitHub gecikmesinin kendisi; sürüm değişince sayacın sıfırlanması.

## Context
- İlgili modüller: `config` (`ForwardConfig`), `forward_tracker`.
- Bağımlılıklar: 0005 (Q07, AC35), 0027.

## Acceptance Criteria
- [ ] AC01: 12 saat içindeki kayıt zamanında, 12 saat + 1 sn sonraki değil (`test_ac35_on_time_window_is_twelve_hours_after_data`).
- [ ] AC02: Eski kuralla "sonradan" işaretli ama 12 saat içindeki karar zamanında sayılır.
- [ ] AC03: 12 saatten geç karar "sonradan oluşturuldu" kalır.
- [ ] AC04: Kayıtta zamanında işaretli karar zamanında kalır.
- [ ] AC05: Piyasası tanınmayan varlıkta kayıtlı bayrak geçerlidir.

## Definition of Done
- [ ] Her kriter bir pytest testi; yeşil test pipeline.

---

## SCORECARD
| Metrik | Değer |
|--------|-------|
| Spec revizyon sayısı | 1 |
| Düzeltme turu sayısı | 0 |
| Bulgu gerçek/gürültü oranı | – |
| Regresyon sayısı | 0 |
| Kaçan hata | 0 |
