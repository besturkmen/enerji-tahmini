# Akıllı Ofis Enerji Planlama ve Tüketim Tahmin Sistemi – Proje Raporu

**Hedef:** Ertesi günün toplam cihaz enerji tüketimi (`daily_energy_kwh`, kWh)
**Veri:** UCI Machine Learning Repository – Appliances Energy Prediction (DOI [10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G), CC BY 4.0)
**Kod:** Bütün analiz [`notebooks/enerji_tahmini.ipynb`](notebooks/enerji_tahmini.ipynb) içinde. Bu rapordaki her sayı, tablo ve şekil o notebook'tan geliyor.

> **Okuma notu:** Rapor bölümleri ödevin istediği sırada. Notebook'ta numaralar farklı; her başlığın yanında notebook'taki karşılığını *(nb §N)* olarak yazdım. Şekil numaraları notebook ile aynı.

---

## 1. Yönetici özeti

- **Ne yaptım?** 4,5 aylık 10 dakikalık ölçümleri (19.735 kayıt) günlük toplama çevirdim. Ertesi günün tüketimini tahmin etmek için basit kuralları (baseline), Ridge ve Random Forest'ı karşılaştırdım. Seçtiğim modeli en sonda, hiç görmediği 20 günlük bir test döneminde bir kez ölçtüm.
- **Veri:** 136 geçerli ve ardışık gün (12.01–26.05.2016). İlk 7 günü geçmiş bilgisi olmadığı için çıkardım; modellemede 129 gün kaldı. Tarih sırasına göre bölme: eğitim 90, doğrulama 19, test 20 gün.
- **Ana bulgu:** Bu evde günlük tüketim **insan davranışına bağlı ve günden güne çok değişiyor** (ortalama 14 kWh, ama 5–27 kWh arası). Takvim, dünkü hava ve geçmiş tüketim bu değişimin çok küçük bir kısmını açıklıyor.
- **Test sonucu:** Seçilen model (Ridge, 20 özellik) testte günde ortalama **3,73 kWh** yanıldı (WAPE %27,3). "Dünkü tüketim" kuralından %11 iyi, ama **son 7 gün ortalamasından (3,31) ve uzun dönem ortalamasından (3,33) yaklaşık %12 kötü.** Temel neden: test dönemi (Mayıs) eğitimden çok daha sıcaktı ve model kışta öğrendiği zayıf sıcaklık ilişkisini Mayıs'a taşıdı. Sonucu modeli değiştirmeden raporladım.
- **Yüksek günler:** Model yüksek tüketimli günleri sürekli **7–8 kWh düşük** tahmin ediyor. Bu günlerde gündüz tekrar eden 3–5 kW'lık tüketim tepeleri var; elimdeki bilgilerle önceden kestirilemiyorlar.
- **Önerim:** Model bugün kullanıma hazır değil. Yöneticiye giden notta ana sayı **son 7 gün ortalaması** ve **±5,4 kWh'lik %80 aralığı** olsun; model deneme süresince "deneysel" olarak izlensin. Veri kalitesi kuralları (K1–K4) sağlanmazsa tahmin yayınlanmasın. Yüksek gün adaylarında hazırlık ~18 kWh'lik üst değere göre yapılsın.
- **Sınır:** Sistem ekipmanı kontrol etmez ve mali karar vermez; yöneticinin hazırlığını destekleyen bir bilgi notudur.

**İş sorularının kısa cevapları:**

| # | Soru | Cevap | Bölüm |
|---|---|---|---|
| 1 | Tüketim ne zaman ve hangi koşullarda yükseliyor? | Mevsim etkisi yok; Pazartesi, Cuma, Cumartesi biraz yüksek; akşam 17–19 zirvesi. Hava ile ilişki zayıf (\|ρ\| < 0,15), aydınlatma ile orta (ρ ≈ 0,33) | 6 |
| 2 | Geçmiş gün tüketimi güçlü bir sinyal mi? | Hayır (r ≈ 0,10); dünkü tüketim kuralı en kötü baseline | 6, 9, 12 |
| 3 | Hava ve aydınlatma doğruluğu artırıyor mu? | Çok az (~%2); günün gerçek havası bilinse bile kazanç yok | 9 |
| 4 | Makine öğrenmesi basit bir kurala göre anlamlı fayda sağlıyor mu? | Hayır; testte son 7 gün ortalamasının gerisinde | 10 |
| 5 | Yüksek günlerde sürekli düşük tahmin var mı? | Evet (114 günde −7,5 kWh, testte −8,0 kWh) | 11 |
| 6 | Hata planlama için kabul edilebilir mi? | Günlük planlama için sınırlı (9/20 gün ±3 kWh içinde); haftalık/aylık toplam için daha iyi (%4–7) | 11 |
| 7 | Model ne zaman kullanılmamalı ya da insan incelemeli? | Veri kalitesi kuralları bozulduğunda, görülmemiş sıcaklıklarda, yüksek gün adaylarında, tatillerde, alarm açıkken | 13 |

---

## 2. İş problemi, kullanıcı ve karar bağlamı

**Kullanıcı:** Binanın enerji işlerinden sorumlu tesis yöneticisi. Her gün ertesi gün için hazırlık yapıyor: enerji bütçesi, iklimlendirme ve aydınlatma planı, yoğun günlere hazırlık, tasarruf fırsatları. Bunun için **ertesi günün toplam tüketimini** önceden bilmek istiyor.

**Tahmin anı:** *D* gününün tüketimini, *D − 1* günü bittikten sonra (gece yarısı) tahmin ediyorum. Modele sadece o anda bilinen bilgiler girebilir: *D − 1* ve öncesinin ölçümleri ve *D*'nin takvim bilgisi (haftanın günü, tatil).

**Sistemin yapmadıkları:** Ekipmanı açıp kapatmaz, ayar değiştirmez; bütçe, tarife ya da satın alma kararı vermez.

**Başarı ölçütü:** Yüksek bir skor tek başına yetmez. Model en basit kurala (ör. "son 7 günün ortalaması") göre anlamlı fayda sağlamalı ve hatası kWh olarak, yöneticinin anlayacağı şekilde açıklanmalı.

> **Kapsam notu:** Ödevdeki senaryo bir ofis binası; kullandığım veri ise Belçika'daki düşük enerjili bir **evden** geliyor (T4 "office room" evin çalışma odası). Çalışan sayısı, doluluk, mesai saati gibi bilgiler veride yok ve eklemedim. Bu çalışma yöntemi gösteriyor; sonuçlar bir ofise aynen taşınamaz.

---

## 3. Veri kaynağı, lisans, zaman aralığı ve veri sözleşmesi *(nb §1)*

| Alan | Bilgi |
|---|---|
| Veri seti | Appliances Energy Prediction |
| Yayıncı | UCI Machine Learning Repository (bağış: 14.02.2017) |
| Adres | https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction |
| DOI | 10.24432/C5VC8G |
| Lisans | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Kullanılan dosya | `energydata_complete.csv` (zip içinden) → `data/raw/energydata_complete.csv` |
| İndirme tarihi | 19.11.2026 |
| SHA-256 | `2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d` |
| Zaman aralığı | 11.01.2016 17:00 – 27.05.2016 18:00, 10 dakikalık adım (138 takvim günü) |
| Boyut | 19.735 satır × 29 kolon |
| Atıf | Candanedo, L. (2017). *Appliances Energy Prediction* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VC8G |
| Tanıtım makalesi | Candanedo, L. M., Feldheim, V., & Deramaix, D. (2017). Data driven prediction models of energy use of appliances in a low-energy house. *Energy and Buildings*, 140, 81–97. |

**Ölçümler:** `Appliances` (hedefin kaynağı) ve `lights` sayaçla 10 dakikada bir kaydedilmiş, birim **Wh / 10 dk**. İç sıcaklık ve nem (T1–T9, RH_1–RH_9) kablosuz sensörlerden; dış hava (T_out, RH_out, Windspeed, Press_mm_hg, Visibility, Tdewpoint) Chièvres Havalimanı istasyonundan saatlik alınıp 10 dakikaya bölünmüş. `rv1` ve `rv2` rastgele sayılar ve birbirinin aynısı; kullanmadım.

**Kolon adlarını dosyadan kontrol ettim:** UCI'deki 29 değişken dosyayla aynı sırada ve aynı adlarla örtüşüyor (UCI'deki `To` ve `Pressure`, dosyada `T_out` ve `Press_mm_hg`).

**Veri sözleşmesi** ([`outputs/veri_sozlesmesi.csv`](outputs/veri_sozlesmesi.csv)): her kolonun açıklaması, birimi, kaynağı, projedeki rolü, beklenen fiziksel aralığı ve tahmin anında mevcut olup olmadığı. Bütün ölçümler gün bitince elde edildiği için modelde sadece **geçmiş günlerin** değerlerini kullandım.

---

## 4. Veri kalite raporu *(nb §2)*

Ödevin zorunlu kontrollerini ham 10 dakikalık veride yaptım ([`outputs/veri_kalite_raporu.csv`](outputs/veri_kalite_raporu.csv)):

| Kontrol | Sonuç | Karar |
|---|---|---|
| Boyut, kolonlar, tipler | 19.735 × 29; `date` dışındaki 28 kolon sayısal | `date` → datetime |
| En erken / en geç tarih | 11.01.2016 17:00 / 27.05.2016 18:00 | İlk ve son gün kısmi (Bölüm 5) |
| Yinelenen zaman damgası | 0 | — |
| Zaman boşlukları | 0; yaz saati geçişinde (27.03) boşluk ya da tekrar yok | — |
| Eksik değer (alan ve ay bazında) | 0 | — |
| Sözleşme aralıkları | 0 aralık dışı değer | — |
| Enerji: sıfır / negatif | 0 (en küçük 10 Wh) | — |
| Enerji: yüksek değerler | En büyük 1.080 Wh / 10 dk (≈ 6,5 kW) | Bir ev için mümkün → **silmedim** |
| Enerji: takılı sayaç | En uzun sabit seri 110 dk | Takılma yok |
| İç/dış sıcaklık | T6 ile T_out arasında r = 0,975 | Tutarlı |
| **Dış nem sensörü RH_6** | Mart'tan itibaren istasyondan kopuyor; Nisan–Mayıs'ta 41 günde %1–5'e düşüyor (istasyon ~%52) | **Sensör arızası** → RH_6'yı çıkardım, `RH_out`'u kullandım |
| İstasyon çözünürlüğü | Saatlik veri; görüş mesafesi 40 km'de takılıyor | `Visibility`'yi kullanmadım |

![RH_6 sensör sorunu](figures/k1_rh6_sensor_sorunu.png)

**Bulgu:** Veri yapısal olarak temiz; tek önemli sorun RH_6 sensörü. **Operasyonel anlam:** Bina sensörleri bağımsız bir kaynakla karşılaştırılmadan modele girmemeli; bu kontrolü yayın kurallarına da koydum (Bölüm 13). Bu aşamada hiçbir satırı silmedim, hiçbir değeri değiştirmedim.

---

## 5. Günlük toplulaştırma ve birim dönüşümü *(nb §3)*

**Gün:** 00:00 – 23:50 arasındaki kayıtlar. Tam bir günde **144** kayıt olmalı (24 × 6).

**Dönüşüm:** `Appliances` her satırda o 10 dakikada harcanan enerji (Wh). Bu yüzden günlük enerji ortalama değil **toplam**:

  `daily_energy_kwh = Σ Appliances (144 kayıt) / 1000`

**Sağlama:** 12.01.2016'da 144 kaydın toplamı 12.340 Wh = **12,34 kWh**. Günlük toplamların toplamı (1.928,01 kWh) ham verinin toplamına tam eşit.

**Kapsama:** 138 günün 136'sı tam. Sadece 11.01 (42 kayıt, %29) ve 27.05 (109 kayıt, %76) kısmi.

![Şekil 1 – Günlük ölçüm kapsaması](figures/01_gunluk_kapsama.png)

**Karar:** Kapsaması %95'in altındaki (144 kaydın 137'sinden azı gelen) günleri çıkardım; sıfırla doldurmadım, ölçeklemedim. Bıraksaydım 11.01 sadece 7 saatlik tüketimle 5,7 kWh görünür, hem hedefi hem ertesi günün `lag_1`'ini bozardı.

**Sonuç:** **136 geçerli ve ardışık gün** (12.01.2016 – 26.05.2016); en az 90 gün şartı sağlanıyor. Ortalama 14,03 kWh (std 4,37; en düşük 5,40; en yüksek 27,15). Tablo: [`outputs/gunluk_hedef.csv`](outputs/gunluk_hedef.csv).

---

## 6. Keşifsel analiz ve iş bulguları *(nb §4)*

> **Sınırlılık:** EDA'yı test dönemi dahil 136 günün tamamında yaptım. Bu yüzden EDA'dan sadece genel yöntem kararları aldım, sayısal eşik ya da parametre belirlemedim; bütün seçimleri eğitim ve doğrulama sonuçlarına göre yaptım ve testi en sonda bir kez kullandım.

**Şekil 2 – Zaman serisi**

![Şekil 2 – Zaman serisi](figures/02_zaman_serisi.png)

- **Bulgu:** Tüketim günden güne çok değişiyor (5,4–27,2 kWh). Aylık ortalamalarda eğilim yok (13,4–14,5 kWh), dış sıcaklık ~4'ten ~14 °C'ye çıktığı hâlde.
- **Operasyonel anlam:** Uzun dönem ortalaması (~14 kWh) bütçe için iyi bir referans; tek bir gün ±5 kWh kolayca sapıyor.

**Şekil 3 – Hedef dağılımı**

![Şekil 3 – Hedef dağılımı](figures/03_hedef_dagilimi.png)

- **Bulgu:** Medyan 13,3 kWh; günlerin yarısı 10,8–16,1 kWh. Sağa çarpık; 24 kWh üstünde 4 aykırı gün, üçü Cuma.
- **Operasyonel anlam:** Asıl planlama riski nadir ama çok yüksek günler.

**Şekil 4 – Haftanın günleri**

![Şekil 4 – Haftanın günleri](figures/04_haftanin_gunleri.png)

- **Bulgu:** Pazartesi (16,0), Cumartesi (15,3), Cuma (14,9) yüksek; Salı–Perşembe 12,6–13,0. Hafta sonu farkı anlamlı değil (p ≈ 0,11).
- **Operasyonel anlam:** Ev olduğu için ofisteki "hafta sonu düşük" deseni yok; takvimin etkisi zayıf–orta.

**Şekil 5 – Hava ve tüketim**

![Şekil 5 – Hava ve tüketim](figures/05_hava_ve_tuketim.png)

- **Bulgu:** Sıcaklık, nem, rüzgâr, basınç için \
- **Operasyonel anlam:** ρ\

**Şekil 6 – Korelasyon**

![Şekil 6 – Korelasyon](figures/06_korelasyon.png)

- **Bulgu:** Hava değişkenleri birbiriyle güçlü ilişkili (sıcaklık–çiy noktası ρ ≈ 0,90).
- **Operasyonel anlam:** Doğrusal modelde düzenlileştirme (Ridge) gerekiyor.

**Şekil 7 – Geçmiş gün sinyali**

![Şekil 7 – Geçmiş gün sinyali](figures/07_gecmis_gun_sinyali.png)

- **Bulgu:** Dün ile bugün arasında r ≈ 0,10; bütün otokorelasyonlar rastlantı bandının içinde.
- **Operasyonel anlam:** "Dün kadar tüketiriz" kuralı zayıf; geçmiş günlerin ortalaması daha kararlı.

**Şekil 8 – Gün içi profil**

![Şekil 8 – Gün içi profil](figures/08_gun_ici_profil.png)

- **Bulgu:** Gece ~0,3 kW; akşam 17–19 zirvesi ~1,1 kW; hafta sonu sabahları daha yüksek.
- **Operasyonel anlam:** Yüksek beklenen günlerde izlenecek saatler 17:00–20:00.

**1. iş sorusunun cevabı:** Günlük tüketim belli bir mevsime ya da havaya bağlı olarak yükselmiyor; hafta başı ve sonunda biraz daha yüksek, akşam saatlerinde yoğunlaşıyor, ama büyük ölçüde günlük insan davranışına bağlı. Bu yüzden amacım modelin basit kuralları geçip geçemediğini dürüstçe ölçmekti.

---

## 7. Özellik mühendisliği *(nb §5)*

**Kural:** *D* satırına sadece *D − 1* ve öncesinde ölçülmüş bilgi girer; tek istisna önceden bilinen takvim. Bütün geçmiş özelliklerini `shift(1)` ile kaydırılmış seriden ürettim; kodda `shift(-1)` yok.

| Grup | Özellikler | Not |
|---|---|---|
| Takvim (4) | `haftanin_gunu`, `hafta_sonu`, `ay`, `tatil` (Belçika resmî tatilleri) | Veri sadece Ocak–Mayıs'ı kapsadığı için mevsim yerine ay |
| Geçmiş tüketim (6) | `lag_1`, `lag_7`, `ort_3`, `ort_7`, `std_7`, `max_7` | Ödevin istediği listenin tamamı |
| Hava ve operasyon (11, önceki gün) | Dış sıcaklık ortalama/min/max/aralık; nem ortalaması ve std; rüzgâr; basınç; iç–dış sıcaklık farkı; `lights_kwh_dun`; `HDD_dun` | `_dun` = D − 1 günü |
| Türetilmiş fiziksel değişken | **Isıtma derece-gün** HDD = max(0, 18 °C − ortalama dış sıcaklık) | Binanın ısıtma ihtiyacının standart ölçüsü |
| Üst sınır kolonları (10) | Aynı günün gerçek havası (`_aynigun`) | **Bilerek sızıntılı**; sadece etiketli deneyde |

Ayrıca: RH_6 yerine `RH_out` kullandım; görüş mesafesi ve çiy noktası bilgi tekrarı olduğu için dışarıda; `lag_7` ve 7 günlük pencereler hesaplanamadığı için ilk 7 günü çıkardım (136 → **129 gün**, 19.01–26.05.2016).

**Sızıntı testleri (hepsi geçti):**
1. **Değer eşleşmesi:** `lag_1` = y(D−1), `lag_7` = y(D−7), hava özellikleri = D−1'in değerleri.
2. **Pencere testi:** `ort_7` ve `max_7` sadece D−7 … D−1 aralığından.
3. **Bozma testi:** 129 günün her birini tek tek bozdum; hiçbirinde o günün kendi özellikleri değişmedi. Aynı test, kaydırılmamış bir hava değişkenindeki sızıntıyı yakalıyor.

Veri sözlüğü **Ek B**'de ve [`outputs/ozellik_sozlugu.csv`](outputs/ozellik_sozlugu.csv) dosyasında; özellik tablosu [`outputs/ozellik_tablosu.csv`](outputs/ozellik_tablosu.csv) (129 × 32).

---

## 8. Zaman bazlı doğrulama tasarımı *(nb §6)*

Veriyi rastgele karıştırmadım, **tarih sırasına göre** böldüm:

| Dönem | Tarih | Gün | Oran | Ort. tüketim (kWh) | Dünkü ort. dış sıcaklık |
|---|---|---|---|---|---|
| Eğitim | 19.01.2016 – 17.04.2016 | 90 | %69,8 | 14,04 | 5,9 °C |
| Doğrulama | 18.04.2016 – 06.05.2016 | 19 | %14,7 | 13,25 | 7,8 °C |
| Test | 07.05.2016 – 26.05.2016 | 20 | %15,5 | 13,68 | **14,4 °C** |

![Şekil 9 – Veri bölme](figures/09_veri_bolme.png)

- **Parametre arama:** sadece eğitim döneminde, 5 katlı `TimeSeriesSplit` ile; her katta model sadece geçmiş günlerle eğitilip sonraki günlerde ölçülüyor (Şekil 10).
- **Model karşılaştırma:** aramaya girmemiş doğrulama dönemi + 5 katın değerlendirme günleri (toplam 94 gün).
- **Ön işleme** (standartlaştırma, one-hot) `Pipeline` içinde; her seferinde sadece o anki eğitim verisinden öğreniliyor.
- **Final test:** en sonda, bir kez. Seçilen model eğitim + doğrulama (109 gün) ile aynı ayarlarla yeniden eğitildi.

![Şekil 10 – TimeSeriesSplit](figures/10_timeseriessplit.png)

**Bulgu:** Tüketim dönemler arasında benzer, ama **hava çok farklı**: test tamamen Mayıs ve çok daha sıcak. Eğitimde Mayıs hiç yok; one-hot kodlamada bilinmeyen ay sıfır vektöre çevriliyor.

---

## 9. Baseline ve model karşılaştırması *(nb §7)*

**Metrikler:** MAE (ana metrik: günde ortalama kaç kWh yanılıyorum), RMSE (büyük hataları daha çok cezalandırır), WAPE (Σ|hata| / Σ gerçek; yüzde hata), ortalama hata (> 0 fazla, < 0 az tahmin).

**Karşılaştırdıklarım:** dört basit kural (dünkü tüketim, geçen haftanın aynı günü, son 7 gün ortalaması, eğitim ortalaması); Ridge (`alpha` için 0,01–1000 arası 12 değer); Random Forest (300 ağaç, 27 parametre kombinasyonu); Ridge ile özellik grubu deneyleri; ve etiketli bir üst sınır deneyi (aynı günün gerçek havası).

| Deney | CV MAE (ort ± std) | Doğrulama MAE | 94 gün birleşik MAE | Yüksek gün MAE |
|---|---|---|---|---|
| Baseline: dünkü tüketim (lag_1) | 4,56 ± 0,58 | 3,07 | 4,26 | 8,06 |
| Baseline: geçen hafta aynı gün (lag_7) | 4,49 ± 1,44 | **2,58** | 4,11 | 6,59 |
| Baseline: son 7 gün ortalaması | 3,46 ± 0,57 | 3,07 | 3,38 | 7,06 |
| Baseline: eğitim ortalaması | 3,23 ± 0,49 | 2,93 | 3,17 | 7,10 |
| Ridge – Takvim | 3,23 ± 0,49 | 2,94 | 3,18 | 7,12 |
| Ridge – Takvim + geçmiş | 3,23 ± 0,49 | 2,90 | 3,17 | 7,11 |
| Ridge – Tümü (21) | 3,20 ± 0,60 | 2,71 | 3,10 | 7,50 |
| **Ridge – Tümü, aydınlatma hariç (20)** | 3,20 ± 0,58 | 2,71 | **3,10** | 7,45 |
| Ridge – Tümü, ay hariç (20) | 3,20 ± 0,57 | 2,71 | 3,10 | 7,48 |
| Random Forest – Tümü (21) | 3,25 ± 0,47 | 2,79 | 3,15 | 7,23 |
| *Üst sınır: aynı günün havası (sızıntılı)* | *3,18 ± 0,53* | *2,71* | *seçime katılmadı* | — |

Tam deney tablosu (parametreler, eğitim süreleri, RMSE, WAPE) **Ek C**'de.

![Şekil 11 – Ridge alpha araması](figures/11_ridge_alpha.png)

![Şekil 12 – Deney karşılaştırması](figures/12_deney_karsilastirma.png)

![Şekil 13 – Doğrulama dönemi tahminleri](figures/13_dogrulama_tahminleri.png)

**Model seçimi:** Başta "doğrulama MAE'si en düşük olan seçilir" demiştim; bu kural `lag_7`'yi seçiyordu (2,58). Ama `lag_7` eğitim içindeki katlarda en kararsız kuraldı (4,49 ± 1,44); 19 günlük tek bir dönemdeki başarısı büyük ihtimalle şanstı. Ödev de seçimde baseline iyileşmesi, MAE, yüksek gün hatası, açıklanabilirlik ve kullanılabilirliğin **birlikte** değerlendirilmesini istiyor. Bu yüzden kuralı **test setine bakmadan** çoklu ölçüte çevirdim: 94 günlük birleşik MAE, yüksek gün MAE'si, katlar arası kararlılık ve açıklanabilirlik. Birleşik MAE'si en düşük model seçilir; en iyiye %2'den yakın daha basit bir model varsa o tercih edilir.

**Seçilen:** `Ridge – Tümü, aydınlatma hariç` (20 özellik, `alpha` ≈ 123,3); %2 içindeki dört adayın en basiti.

**Bulgular:**
- **2. soru:** Geçmiş tüketim zayıf bir sinyal; en kötü kural dünkü tüketim. Takvime geçmiş tüketimi eklemek MAE'yi sadece 3,18'den 3,17'ye indiriyor.
- **3. soru:** Hava özellikleri ~%2 kazandırıyor (3,17 → 3,10); aydınlatmayı çıkarmak bir şey değiştirmiyor; günün gerçek havası bilinse bile kazanç yok.
- En iyi model en iyi baseline'dan sadece ~%2 iyi. Yüksek günlerde bütün yöntemler 7–7,5 kWh az tahmin ediyor.

---

## 10. Final test sonuçları *(nb §8)*

Seçilen modeli 109 günle (19.01–06.05.2016) aynı ayarlarla yeniden eğittim ve testte (07.05–26.05.2016, 20 gün) **bir kez** ölçtüm. Diğer modelleri testte çalıştırmadım. Yüksek/düşük gün eşikleri eğitimden: Q3 = 16,45 kWh, Q1 = 11,20 kWh.

| Yöntem | MAE (kWh) | RMSE (kWh) | WAPE | Ort. hata | Modelin iyileşmesi |
|---|---|---|---|---|---|
| **Seçilen model (Ridge)** | **3,73** | **4,49** | **%27,3** | **+1,02** | — |
| Baseline: dünkü tüketim (lag_1) | 4,20 | 5,97 | %30,7 | −0,33 | **+%11,2** |
| Baseline: geçen hafta aynı gün (lag_7) | 3,76 | 5,66 | %27,5 | −0,64 | +%0,9 |
| Baseline: son 7 gün ortalaması | 3,31 | 4,71 | %24,2 | −0,60 | −%12,7 |
| Baseline: eğitim+doğrulama ortalaması | 3,33 | 4,37 | %24,3 | +0,22 | −%12,0 |

![Şekil 14 – Final test: gerçek–tahmin, zaman içi hata, hata dağılımı](figures/14_final_test.png)

**En büyük beş hata:**

| Tarih | Gün | Gerçek | Tahmin | Hata |
|---|---|---|---|---|
| 13.05 | Cuma | 24,28 | 16,09 | −8,19 |
| 21.05 | Cumartesi | 23,28 | 15,36 | −7,92 |
| 26.05 | Perşembe | 21,17 | 13,43 | −7,74 |
| 10.05 | Salı | 9,50 | 15,80 | +6,30 |
| 08.05 | Pazar | 9,87 | 15,83 | +5,96 |

**Gün tiplerine göre:** 3 yüksek günde (> 16,45 kWh) ortalama hata **−7,95 kWh**, 7 düşük günde (< 11,20 kWh) **+4,94 kWh**; 10 normal günde MAE **1,62 kWh**. Tahminler 12,7–16,1 kWh arasında kalırken gerçek değerler 9,3–24,3 kWh.

**Teşhis (modeli değiştirmeden):** Testte ortalama tahmin +0,80 kWh yukarı kaydı; bunun **+0,66 kWh'i sıcaklık özelliklerinden**, +0,31 kWh'i geçmiş tüketimden geliyor. Test dönemi eğitimden çok daha sıcaktı (dünkü ortalama 14,4 °C'ye karşı 6,2 °C); model kışta öğrendiği zayıf sıcaklık ilişkisini Mayıs'a taşıdı.

**4. iş sorusu:** Bu veriyle model, "son 7 günün ortalaması" kuralından **daha iyi değil.** Sonucu modeli değiştirmeden raporladım; iyileştirme fikirleri Bölüm 14'te.

---

## 11. Hata analizi ve vaka incelemeleri *(nb §9)*

Seçilen modelin hatalarını 114 gün boyunca izledim: test öncesi 94 gün (CV katları + doğrulama) ve 20 test günü.

![Şekil 15 – Hata zaman içinde ve sıcaklıkla](figures/15_hata_zaman_sicaklik.png)

![Şekil 16 – Hata ve koşullar](figures/16_hata_kosullar.png)

- **Tahminler ortalamaya toplanıyor:** yüksek günlerde ortalama **−7,5 kWh**, düşük günlerde **+3,7 kWh** hata; normal günlerde MAE sadece 1,3 kWh.
- **Yanlılık dönemle yön değiştiriyor:** kış ağırlıklı CV katlarında −1,06 kWh, doğrulamada +0,85, testte +1,02.
- **Pazartesi ve Cuma** MAE'si en yüksek (4,9 ve 4,6 kWh), çünkü yüksek günler bu günlerde yoğunlaşıyor (örnek sayısı az, dikkatli yorumlanmalı).

**Planlama açısından (6. iş sorusu):** Testte model günlerin **9/20'sinde** ±3 kWh içinde kaldı, son 7 gün ortalaması 14/20'sinde. 20 günlük toplamda model **+%7,4** fazla tahmin etti (294'e karşı 274 kWh); uzun dönem ortalaması +%1,6, son 7 gün ortalaması −%4,4 saptı. Yani günlük planlama için hata yüksek, haftalık/aylık toplamlar için basit ortalamalar daha güvenilir.

**Dört vaka (test döneminden):**

| Vaka | Gün | Gerçek → Tahmin | Modelin gördüğü | Gün içinde olan |
|---|---|---|---|---|
| A – En yüksek tüketim | 13.05 Cuma | 24,3 → 16,1 (−8,2) | Önceki hafta düşüktü; ortalamaya dönüş +1,3, sıcak hava +0,8 kWh | 06–17 arası tekrar eden 3–4 kW'lık tepeler; gündüz ort. 1,5 kW (normalde 0,7) |
| B – En düşük tüketim | 20.05 Cuma | 9,3 → 14,6 (+5,3) | Normal bir geçmiş; geçen haftanın aynı günü yüksekti (`lag_7` +0,7) | Gün boyu gece seviyesine yakın (0,4 kW); akşam zirvesi yok |
| C – En büyük fazla tahmin | 10.05 Salı | 9,5 → 15,8 (+6,3) | Dün çok sıcaktı (18,5 °C) → sıcaklık +1,1 kWh | Gündüz 0,34 kW, neredeyse gece seviyesi |
| D – En büyük az tahmin* | 21.05 Cumartesi | 23,3 → 15,4 (−7,9) | Dün ve son hafta düşüktü; ortalamaya dönüş +1,0 kWh | 08–16 arası tekrar eden 3–5 kW'lık tepeler; gündüz ort. 1,6 kW |

\* En büyük negatif hata (13.05) en yüksek tüketimli günle aynı olduğu için ikinci en büyük negatif hatayı inceledim.

![Şekil 17 – Vaka günlerinin gün içi profilleri](figures/17_vaka_profilleri.png)

**Ortak ders:** Yüksek ve düşük günleri ayıran şey **gündüz kullanımı**. Yüksek günlerdeki tekrar eden güçlü tepeler büyük bir cihazın birkaç kez çalışmasıyla **uyumlu** (veride cihaz bilgisi yok, kanıtlayamam); düşük günlerde gündüz tüketimi gece seviyesinde. Bunu önceden gösteren bir bilgi modelde yok. **5. iş sorusu:** Evet, model yüksek günleri sürekli düşük tahmin ediyor. Ayrıntılar: [`outputs/vaka_incelemeleri.csv`](outputs/vaka_incelemeleri.csv).

---

## 12. Özellik etkisi ve model yorumu *(nb §10)*

İki yöntem kullandım: Ridge katsayılarının katlar boyunca ve final modelde karşılaştırılması, ve test döneminde permutation importance (200 tekrar, özellik ve grup düzeyinde).

![Şekil 18 – Ridge katsayıları](figures/18_ridge_katsayilari.png)

![Şekil 19 – Permutation importance](figures/19_permutation_importance.png)

**Bulgular (bu veri ve model içindeki ilişkiler; neden-sonuç değil):**
- **Bütün etkiler çok küçük:** en büyük katsayı 0,39 kWh / 1 std, hedefin std'si 4,36 kWh. Model pratikte sabit terime (13,87 kWh) küçük düzeltmeler ekliyor.
- **İşareti değişmeyen ilişkiler** (30 katsayının 15'i): `lag_1` (+0,28) ve `lag_7` (+0,30) pozitif; `ort_7` (−0,39) ve `max_7` (−0,21) negatif ("ortalamaya dönüş"); Pazartesi (+0,28) daha yüksek, Salı ve Perşembe daha düşük tahminle ilişkili.
- **Sıcaklığın işareti ters döndü:** kış ağırlıklı katlarda "soğuk günden sonra biraz daha yüksek", Nisan–Mayıs'ı da gören final modelde "sıcak günden sonra biraz daha yüksek" (`T_out_max_dun` +0,14). Etkinin yönü eğitim dönemine bağlı; bu evde güvenilir bir sıcaklık ilişkisi yok. Testteki fazla tahminin kaynağı da bu.
- **Permutation importance:** Hiçbir özelliği karıştırmak test MAE'sini 0,03 kWh'ten fazla artırmıyor; **sıcaklık grubunu karıştırmak MAE'yi düşürüyor** (−0,09 kWh).

**Doğru ifade örneği:** "Bu veri ve model içinde, son haftanın tüketiminin düşük olması ertesi gün için biraz daha yüksek tahminle ilişkili." "Sıcaklık tüketimi artırır" diyemem.

---

## 13. Operasyonel öneri ve sınırlılıklar *(nb §11)*

> **Kapsam sınırı:** Sistem otomatik ekipman kontrolü yapmıyor ve otomatik mali karar önermiyor. Çıktı, tesis yöneticisinin hazırlığı için bir bilgi notu; son karar her zaman insanda.

### 13.1 Hesapladığım dayanaklar

| Ölçü | Seçilen model | Son 7 gün ortalaması |
|---|---|---|
| Test öncesi MAE (94 gün) | 3,10 kWh | 3,38 kWh |
| %80 hata aralığı (test öncesinden) | ±5,10 kWh | ±5,37 kWh |
| Test MAE | 3,73 kWh | 3,31 kWh |
| Testte aralık içinde kalan gün | 13 / 20 | 17 / 20 |
| Testte yüksek günlerin ortalama hatası | −7,95 kWh | −10,43 kWh |

Testte model tahminlerinin hiçbiri yüksek gün eşiğini (16,45 kWh) aşmadı; gerçekte 3 yüksek gün oldu. Planlama üst değeri (eğitim + doğrulama ortalaması + 1 std): **18,3 kWh**.

**Yayın kontrol listesi** ([`outputs/yayin_kontrolu.csv`](outputs/yayin_kontrolu.csv)):

| Kod | Kural | Tür |
|---|---|---|
| K1 | Dünün ölçüm kapsaması ≥ %95 (144 kaydın en az 137'si) | Engelleyici |
| K2 | Son 7 günün hepsi K1'i sağlıyor | Engelleyici |
| K3 | Dünün dış hava verisinde (T_out, RH_out, rüzgâr, basınç) eksik yok | Engelleyici |
| K4 | Dünün enerji değerleri sözleşme aralığında (0–2000 Wh / 10 dk) | Engelleyici |
| U1 | Dünkü ortalama dış sıcaklık eğitimde görülen aralığın dışında (−2,9 – 15,3 °C) | Uyarı |

Geriye dönük uyguladığımda 138 tahmin gününün **130'unda** tahmin yayınlanır, **8'inde** yayınlanmazdı (12.01, 13–18.01, 28.05). Testte günlerin **10/20'sinde** U1 uyarısı çıkardı; o günlerde model MAE'si 4,06 kWh, ortalama hatası **+2,31 kWh**.

**İzleme alarmları** (eşikler test öncesi dönemin %90'lık değerlerinden): son 7 günün MAE'si > **4,39 kWh** (performans) ya da son 7 günün ortalama hatası mutlak değerce > **2,53 kWh** (yanlılık). Geriye dönük denemede yanlılık alarmı test döneminin 3. gününde (09.05) çalıştı.

![Şekil 20 – İzleme eşiklerinin geriye dönük denemesi](figures/20_izleme_esikleri.png)

### 13.2 Tesis yöneticisi için bir sayfalık özet

Her gece ertesi günün toplam elektrik tüketimi (aydınlatma hariç cihazlar, kWh) için bir **tahmin notu** hazırlanır. Not hazırlığa yardım eder; ekipmanı açıp kapatmaz, bütçe ya da satın alma kararı vermez. Bu kararlar sizde.

**1. Tahmin nasıl okunur?** Not üç satırdan oluşur (sayılar örnek):

| Satır | Örnek | Anlamı |
|---|---|---|
| Ana sayı | **14,1 kWh** | Son 7 günün ortalama tüketimi; yarın için en olası seviye |
| Olası aralık | **9–19 kWh** | Günlerin yaklaşık %80'inde gerçek tüketim bu aralıkta kaldı |
| Model görüşü | 13,8 kWh *(deneysel)* | Makine öğrenmesi modelinin tahmini; deneme süresince sadece karşılaştırma için |

Ana sayı olarak **son 7 günün ortalamasını** öneriyorum, çünkü testte model bundan daha iyi değildi (ortalama sapma 3,7'ye karşı 3,3 kWh). Model Bölüm 9'da seçildiği gibi kalıyor; değişen sadece **hangi sayının öne konduğu**. Bu tercih yeni verilerle 4–8 haftalık bir denemeden sonra tekrar değerlendirilmeli.

**2. Beklenen hata ne demek?**
- Tipik günlük sapma **±3,3 kWh**; normal bir günün yaklaşık **dörtte biri**, ya da akşam yoğun saatinde yaklaşık **3 saatlik** tüketim.
- Bazı günlerde sapma çok daha büyük olabilir: testte en büyük üç sapma **7–13 kWh** idi ve üçü de beklenenden çok **yüksek** tüketilen günlerdi.
- **Haftalık ve aylık toplamlar** günlük sayıdan daha güvenilir: 20 günlük test toplamında fark sadece **%4–7** oldu.

**3. Yüksek tüketim beklenen günlerde ne yapılır?** Sistem yüksek günleri **önceden yakalayamıyor**: testteki 3 yüksek günün hiçbirinde tahmin 16,5 kWh eşiğine ulaşmadı. Bu yüzden:
- Pazartesi ve Cuma, son hafta yüksek bir gün olduysa ya da bildiğiniz bir etkinlik (misafir, toplantı, bakım) varsa o günü **yüksek gün adayı** sayın ve hazırlığı **planlama üst değerine (≈ 18 kWh)** göre yapın.
- Öğlen sayaç verisine bir kez bakın. Gündüz **tekrar eden 3–5 kW'lık sıçramalar** varsa (Bölüm 11, Şekil 17) gün büyük ihtimalle yüksek geçecek; akşam hazırlıklarını **siz** gözden geçirin.
- Gün sonunda sapmayı not edin; bu notlar modeli geliştirmek için en değerli bilgi.

**4. Tahmin hangi durumda yayınlanmaz?** Aşağıdakilerden biri varsa sadece "bugün tahmin yok" ve nedeni bildirilir:
- Dünkü ölçümlerin **%5'inden fazlası eksik** (K1) ya da **son 7 günden** birinde aynı eksiklik var (K2).
- Dünkü **dış hava verisinde** eksik var (K3).
- Sayaç **imkânsız** bir değer vermiş: negatif ya da 10 dakikada 2000 Wh'tan fazla (K4).

Geçmiş veride bu kurallar 138 günün **8'inde** yayını durdururdu (kısmi ilk/son günlerden sonraki günler ve Ocak'ın ilk haftası).

Şu durumlarda sayı yayınlanır ama **"dikkat" etiketi** taşır ve ayrıca incelenmeli: dünkü sıcaklık modelin hiç görmediği aralıktaysa (U1; testte günlerin yarısında oldu ve model o günlerde ortalama 2,3 kWh fazla tahmin etti), resmî tatillerde ve izleme alarmı açıkken.

**5. Ne sıklıkla yeniden değerlendirilmeli?**

| Sıklık | Ne yapılır | Kim |
|---|---|---|
| Her gece | Yayın kontrol listesi (K1–K4, U1) çalışır | Sistem; sonucu yönetici görür |
| Her hafta (Pazartesi) | Son 7 günün sapmasına bakılır. **4,4 kWh'ı** ya da tek yöne kayma **±2,5 kWh'ı** aşarsa analist inceler | Analist |
| Her ay | Model yeni verilerle yeniden eğitilir. Son 4–8 haftada ana sayıdan iyiyse ve **siz onaylarsanız** ana sayı olabilir | Analist + yönetici onayı |
| Hemen | Mevsim değişimi (dikkat etiketleri sıklaşırsa), binada kullanım, ekipman, sayaç ya da sensör değişikliği | Analist |

Geriye dönük denemede haftalık kontrol, test döneminin **3. gününde** (09.05) modelin sürekli fazla tahmin ettiğini yakaladı (Şekil 20).

**Unutmayın:** Veri sadece Ocak–Mayıs dönemini kapsıyor; yaz ve sonbahar hiç sınanmadı. En az bir yıllık veri birikene kadar bu çalışmayı **deneme (pilot)** olarak görün.

### 13.3 Sınırlılıklar

1. **Veri bir ev, ofis değil.** UCI verisi Belçika'daki tek bir evden geliyor; ödevdeki "akıllı ofis" senaryosunu bu veriyle temsil ettim. Ofislerde mesai saati ve doluluk gibi çok daha güçlü düzenler olur; sonuçlar doğrudan bir ofise taşınamaz.
2. **Kısa ve tek mevsimli dönem.** 136 geçerli gün var, kış sonundan bahara. Test 20 gün ve tamamen Mayıs. Tek bir 8 kWh'lık sapma test MAE'sini yaklaşık 0,4 kWh değiştiriyor; metrikler bu yüzden belirsiz.
3. **Görülmemiş koşullar.** Test dönemindeki sıcaklıklar eğitimdekinden belirgin şekilde yüksek (dünkü ortalama 14,4 °C'ye karşı 6,2 °C). Sıcaklık katsayılarının yönü dönemden döneme değişiyor (Bölüm 12).
4. **Eksik bilgiler.** Evde kaç kişi olduğu, misafir ya da etkinlik gibi bilgiler yok. Yüksek günlerdeki gündüz sıçramaları muhtemelen bunlarla ilgili ve elimdeki özelliklerle öngörülemiyor.
5. **EDA bütün dönemi kapsadı.** Bölüm 6'daki keşifsel analiz test günlerini de içeriyor. Model ve özellik kararlarını test sonuçlarına bakarak vermedim, ama EDA'da gördüğüm genel desenler (ör. haftanın günü) dolaylı olarak test dönemini de yansıtıyor.
6. **Seçim kuralını test öncesinde değiştirdim.** İlk kural (sadece doğrulama MAE'si) `lag_7`'yi seçiyordu. Ödevin çok ölçütlü seçim şartına uymak için kuralı test setine bakmadan **önce** değiştirdim ve gerekçesini Bölüm 9'da yazdım.
7. **13.2'deki ana sayı önerisi test sonucunu kullanıyor.** Bu bir model seçimi değil, bir yayın önerisi. Yeni verilerle yapılacak bir denemeyle doğrulanmadan kalıcı karar sayılmamalı.
8. **Eşikler küçük örnekten.** %80 bandı (±5,4 kWh) ve alarm eşikleri (4,4 / ±2,5 kWh) 94 günden hesaplandı; veri arttıkça yeniden hesaplanmalı.

### 13.4 7. iş sorusunun cevabı

 Model şu durumlarda **kullanılmamalı**: veri kalitesi kuralları (K1–K4) sağlanmadığında; eğitimde görülmemiş sıcaklıklarda (U1) ana sayı olarak; ve ekipman ya da mali kararların otomatik girdisi olarak. Şu durumlarda **insan tarafından ayrıca incelenmeli**: yüksek gün adaylarında, tatillerde ve izleme alarmı açıkken.

---

## 14. Sonuç ve sonraki adımlar

**Sonuç:** Veri kaynağının doğrulanmasından operasyonel öneriye kadar uçtan uca, sızıntısız ve yeniden üretilebilir bir tahmin hattı kurdum. Bu verinin ana mesajı açık: günlük cihaz tüketimi elimdeki bilgilerle **çok sınırlı ölçüde** tahmin edilebiliyor. Seçtiğim Ridge modeli test öncesinde en iyi baseline'dan ~%2 iyiydi; Mayıs'ın sıcak koşullarında ise basit ortalamaların ~%12 gerisinde kaldı. Bu sonucu saklamadım ve test sonrası modeli değiştirmedim. Bunun yerine önerimi sonuca göre şekillendirdim: ana sayı son 7 gün ortalaması, model deneme süresince "deneysel", veri kalitesi kuralları ve izleme alarmları devrede.

**Sonraki adımlar** (her biri yeni veri ve yeni bir test dönemiyle değerlendirilmeli):
1. **Sıcaklık özelliklerini çıkarmak** ya da sadeleştirmek. Katsayıların yön değiştirmesi ve permutation sonucu bunu destekliyor; ama bu fikir test sonucundan doğduğu için **mevcut test setiyle değerlendirilmemeli.**
2. **Daha uzun veri:** yaz ve sonbaharı da içeren en az bir yıl; mevsim etkisi ancak böyle öğrenilir.
3. **Doluluk ve etkinlik bilgisi:** evde kaç kişi var, misafir ya da etkinlik var mı? Yüksek günlerin açıklanamayan gündüz tepeleri muhtemelen bununla ilgili.
4. **Gün içi erken uyarı:** öğlene kadarki tüketime bakan bir "bugün yüksek mi geçecek?" kontrolü.
5. **Aralık tahmini:** tek sayı yerine doğrudan aralık üreten yöntemler (ör. kantil regresyon).
6. **Gerçek bir ofis verisiyle tekrar:** mesai saatleri ve doluluk gibi güçlü düzenler tahmini büyük ölçüde iyileştirebilir.

---

## Son değerlendirme sorusu: agent sistemine geçiş planı *(nb §12)*

**Soru:** Bu sistemi veriyi düzenli izleyen, anomali tespit eden, gerekçeli öneri sunan ve insan onayı olmadan kritik karar vermeyen bir agent sistemine nasıl dönüştürürdünüz?

**Temel ilkem:** Agent **gözler, hesaplar ve önerir**; **uygulamaz**. Bu projede model basit bir kuralı geçemedi ve yüksek günleri öngöremedi (Bölüm 10–13). Bu yüzden bence agent'ın asıl değeri tahmin yapmak değil; veri kalitesini, belirsizliği ve hataları **görünür kılmak**.

**1. Agent'ın görevleri**
- **Veri alma ve kalite kontrolü:** 10 dakikalık sayaç, sensör ve hava verisini okur; K1–K4 kurallarını çalıştırır; sensör tutarsızlıklarını (ör. RH_6, Bölüm 4) ve sayaç takılmasını yakalar.
- **Gece tahmin notu:** 13.2'deki gibi ana sayı, olası aralık, model görüşü ve dikkat etiketleri.
- **Anomali tespiti:** Gün içi tüketim normal profilden saparsa uyarır; örneğin gündüz tekrar eden 3–5 kW sıçramaları (Bölüm 11) ya da gece taban yükünün artması.
- **İzleme:** Haftalık performans ve yanlılık alarmları (13.1), aylık yeniden eğitim denemesi ve karşılaştırma raporu.
- **Geri bildirim:** Yöneticinin gün sonu notlarını (etkinlik, misafir, bakım) kaydeder. Bu, şu an veride olmayan en değerli bilgi.

**2. İnsan onayında kalanlar:** ekipman ayarları; bütçe, tarife ve satın alma kararları; yeni model sürümünü ya da ana sayının kaynağını değiştirmek; kuralları ve eşikleri değiştirmek; veri düzeltmek ve sensör çıkarmak; kurum dışına bildirim.

**3. Veri kaynakları ve araçlar**

| Kaynak / araç | Ne için |
|---|---|
| Enerji sayacı, iç sensörler, meteoroloji istasyonu | Hedef, geçmiş tüketim, hava, tutarlılık kontrolü |
| Ertesi gün hava tahmini; bina etkinlik/doluluk takvimi (yeni) | "Yarın sıcak mı, kalabalık mı?" (şu an sadece dünkü hava ve takvim var) |
| Bu projedeki fonksiyonlar (kalite, özellik, model) | Agent'ın çağırdığı **araçlar**; sayıları bunlar üretir |
| Model sürüm kaydı, denetim günlüğü, bildirim paneli | Hangi tahmin hangi veri ve modelle üretildi; geri alınabilirlik |

Bir dil modeli kullanılırsa sadece araçların çıktısını **açıklar**; sayı üretmez.

**4. Modelin rolü:** Model karar veren değil, **araçlardan biri**. Agent birkaç tahmin yöntemini yan yana çalıştırır (son 7 gün ortalaması, uzun dönem ortalaması, Ridge) ve son 4–8 haftada en iyi olanı, önceden yazılmış bir kurala göre ana sayı adayı yapar; değişikliği insan onaylar. Bu projede model basit kuralı geçemediği için ilk rolü **gölge tahminci**: tahmin üretir ve izlenir, ama yayınlanmaz. Her sayı belirsizlik aralığıyla verilir.

**5. İzleme:** Veri tarafında günlük kapsama, aralık dışı değerler ve sensör çiftlerinin tutarlılığı (T6–T_out, RH_6–RH_out); performans tarafında 7 günlük MAE ve yanlılık (4,4 kWh ve ±2,5 kWh; veriyle yeniden ayarlanır), basit kurala göre fark ve yüksek gün hatası; girdi kayması için eğitim aralığı dışında kalan gün oranı (U1). Testte bu oran %50'ydi; bu bir mevsim değişimi işareti.

**6. Güvenlik kontrolleri**
- **Sadece okuma yetkisi:** Hiçbir kontrol sistemine yazma erişimi yok.
- **Makullük sınırı:** Geçmişte görülen aralığın dışındaki bir tahmin yayınlanmaz, analiste gider.
- **Kanıt şartı:** Her öneri dayandığı veriyi, kuralı ve geçmişteki benzer durumu gösterir.
- **Çapraz kontrol:** Model ile basit kural arasındaki fark aralığı aşarsa öneri "belirsiz" etiketi alır.
- **Temkinli dil:** "X ile ilişkili"; neden-sonuç iddiası yok.
- **Denetim günlüğü ve geri dönüş:** Her öneri ve insan kararı veri ve model sürümüyle kaydedilir; kötüleşen bir model sürümünde yayın basit kurala döner.

**7. Agent'ın öneri üretmemesi gereken durumlar:**
- K1–K4'ten biri bozuksa ya da sensörler birbiriyle çelişiyorsa.
- Model son değerlendirmede basit kuraldan kötüyse.
- Koşullar çoğunlukla eğitimde görülmemişse (sürekli U1) ve yeniden doğrulama yapılmadıysa.
- Binada bilinen bir değişiklikten sonra (tadilat, yeni ekipman), yeniden doğrulamaya kadar.
- Konu yetkisi dışındaysa (güvenlik, sağlık, konfor şikâyeti, mali konular): doğrudan insana yönlendirir.

**8. Prototipten üretime geçiş aşamaları**

| Aşama | Süre | Ne çalışır | Sonraki aşamaya geçiş şartı |
|---|---|---|---|
| 0. Prototip | Bugün | Bu notebook | Tamamlandı |
| 1. Veri hattı | 1–2 ay | Gece çalışan betik, K1–K4, günlük kalite raporu | 30 gün kesintisiz çalışma; raporlar kontrol edildi |
| 2. Gölge mod | 2–3 ay | Tahmin ve öneri üretilir ama yöneticiye gösterilmez; analist haftalık inceler | Yanlış alarm oranı kabul edilebilir; ana sayı kuralı yeni veride doğrulandı |
| 3. Danışman mod | 3–6 ay | Yöneticiye gerekçeli not; her öneri için "kabul / ret + neden" kaydı | Geri bildirimlerle değerlendirme; mevsimlerin çoğu görüldü |
| 4. Üretim | ≥ 12 ay veri | Bütün mevsimler, aylık yeniden eğitim, pano | Yılda bir bağımsız inceleme |

Hiçbir aşamada ekipman kontrolü ya da mali karar otomatik olmaz.

---

## Ekler

### Ek A – Çalıştırma talimatı ve klasör yapısı

Python 3.12 ile test edilmiştir. Veri dosyası repoda bulunur (`data/raw/energydata_complete.csv`).

```bash
git clone https://github.com/besturkmen/enerji-tahmini.git
cd enerji-tahmini
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/enerji_tahmini.ipynb
```

> **Windows notu:** `jupyter` paketinin bazı dosyaları çok derin klasörlerde durur. Repo'yu kısa bir yola klonlayın (ör. `C:\projeler\enerji-tahmini`); aksi hâlde `pip install` Windows'un 260 karakterlik yol sınırına takılabilir.

Notebook baştan sona çalıştığında `figures/` ve `outputs/` klasörlerindeki bütün dosyalar yeniden üretilir. Rastgelelik içeren adımlar `RANDOM_STATE = 42` ile sabitlenmiştir.

Veriyi elle indirmek isterseniz: [UCI sayfasındaki](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) zip dosyasından `energydata_complete.csv` dosyasını `data/raw/` klasörüne koyun. Dosyanın doğru olduğu SHA-256 özetiyle kontrol edilebilir (Bölüm 3).

```
enerji-tahmini/
├── README.md                  # Özet, kurulum, çalıştırma
├── RAPOR.md                   # Bu rapor
├── requirements.txt           # Sabitlenmiş paket sürümleri
├── data/raw/                  # Ham UCI verisi (değiştirilmez)
├── notebooks/enerji_tahmini.ipynb
├── figures/                   # Şekil 1–20 ve RH_6 grafiği
└── outputs/                   # Tablolar (aşağıda)
```

| Çıktı dosyası | İçerik |
|---|---|
| `veri_sozlesmesi.csv` | Kolon bazında veri sözleşmesi |
| `veri_kalite_raporu.csv` | Kalite kontrolleri, sonuçları ve kararlar |
| `gunluk_hedef.csv` | 136 günlük hedef tablosu, kapsama bilgisiyle |
| `gunluk_eda.csv` | EDA için günlük tablo |
| `ozellik_tablosu.csv` | 129 × 32 özellik tablosu |
| `ozellik_sozlugu.csv` | Veri sözlüğü (Ek B) |
| `bolme_ozeti.csv` | Eğitim, doğrulama ve test dönemleri |
| `deney_tablosu.csv` | Bütün deneyler (Ek C) |
| `model_secim_tablosu.csv` | Çoklu ölçütlü seçim tablosu |
| `final_test_sonuclari.csv`, `final_test_tahminleri.csv` | Test metrikleri ve günlük tahminler |
| `vaka_incelemeleri.csv` | Dört vaka ve katkı ayrıştırması |
| `ridge_katsayilari.csv`, `permutation_importance.csv` | Model yorumu |
| `yayin_kontrolu.csv` | Yayın kurallarının geriye dönük uygulanması |

### Ek B – Veri sözlüğü (günlük tablo)

| Özellik | Grup | Kaynak kolon | Formül | Birim | Tahmin anında mevcut mu? | Kullanım |
|---|---|---|---|---|---|---|
| daily_energy_kwh | Hedef | Appliances | Σ Appliances (D günü, 144 kayıt) / 1000 | kWh | Hayır – tahmin edilen değer | Hedef (y) |
| haftanin_gunu | Takvim | date | D'nin haftanın günü (0=Pzt … 6=Paz) | kategori | Evet – takvimden önceden bilinir | Ana model |
| hafta_sonu | Takvim | date | 1 eğer haftanin_gunu ≥ 5 | 0/1 | Evet – takvimden önceden bilinir | Ana model |
| ay | Takvim | date | D'nin ayı (1–5) | kategori | Evet – takvimden önceden bilinir | Ana model |
| tatil | Takvim | date + holidays.Belgium(2016) | 1 eğer D Belçika resmî tatili | 0/1 | Evet – takvimden önceden bilinir | Ana model |
| lag_1 | Geçmiş tüketim | Appliances | y(D−1) | kWh | Evet – yalnızca D−1 ve öncesi | Ana model |
| lag_7 | Geçmiş tüketim | Appliances | y(D−7) | kWh | Evet – yalnızca D−1 ve öncesi | Ana model |
| ort_3 | Geçmiş tüketim | Appliances | ortalama y(D−3 … D−1) | kWh | Evet – yalnızca D−1 ve öncesi | Ana model |
| ort_7 | Geçmiş tüketim | Appliances | ortalama y(D−7 … D−1) | kWh | Evet – yalnızca D−1 ve öncesi | Ana model |
| std_7 | Geçmiş tüketim | Appliances | standart sapma y(D−7 … D−1) | kWh | Evet – yalnızca D−1 ve öncesi | Ana model |
| max_7 | Geçmiş tüketim | Appliances | maksimum y(D−7 … D−1) | kWh | Evet – yalnızca D−1 ve öncesi | Ana model |
| T_out_ort_dun | Hava | T_out | D−1 günü ortalama dış sıcaklık | °C | Evet – yalnızca D−1 ve öncesi | Ana model |
| T_out_min_dun | Hava | T_out | D−1 günü en düşük dış sıcaklık | °C | Evet – yalnızca D−1 ve öncesi | Ana model |
| T_out_max_dun | Hava | T_out | D−1 günü en yüksek dış sıcaklık | °C | Evet – yalnızca D−1 ve öncesi | Ana model |
| T_out_aralik_dun | Hava | T_out | T_out_max − T_out_min (D−1) | °C | Evet – yalnızca D−1 ve öncesi | Ana model |
| RH_out_ort_dun | Hava | RH_out | D−1 günü ortalama dış nem | % | Evet – yalnızca D−1 ve öncesi | Ana model |
| RH_out_std_dun | Hava | RH_out | D−1 günü dış nemin standart sapması (değişkenlik) | % | Evet – yalnızca D−1 ve öncesi | Ana model |
| Windspeed_ort_dun | Hava | Windspeed | D−1 günü ortalama rüzgâr hızı | m/s | Evet – yalnızca D−1 ve öncesi | Ana model |
| Press_ort_dun | Hava | Press_mm_hg | D−1 günü ortalama basınç | mm Hg | Evet – yalnızca D−1 ve öncesi | Ana model |
| ic_dis_fark_dun | Türetilmiş (fiziksel) | T1–T5, T7–T9, T_out | ort(iç sıcaklıklar) − ort(T_out), D−1 | °C | Evet – yalnızca D−1 ve öncesi | Ana model |
| lights_kwh_dun | Operasyon | lights | Σ lights (D−1) / 1000 | kWh | Evet – yalnızca D−1 ve öncesi | Ana model |
| HDD_dun | Türetilmiş (fiziksel) | T_out | max(0, 18 − T_out_ort), D−1 (ısıtma derece-gün) | °C·gün | Evet – yalnızca D−1 ve öncesi | Ana model |
| T_out_ort_aynigun | Üst sınır senaryosu | T_out | D günü ortalama dış sıcaklık | °C | HAYIR – D gününün gerçekleşen havası (sızıntılı) | Sadece üst sınır deneyi |
| T_out_min_aynigun | Üst sınır senaryosu | T_out | D günü en düşük dış sıcaklık | °C | HAYIR – D gününün gerçekleşen havası (sızıntılı) | Sadece üst sınır deneyi |
| T_out_max_aynigun | Üst sınır senaryosu | T_out | D günü en yüksek dış sıcaklık | °C | HAYIR – D gününün gerçekleşen havası (sızıntılı) | Sadece üst sınır deneyi |
| T_out_aralik_aynigun | Üst sınır senaryosu | T_out | T_out_max − T_out_min (D) | °C | HAYIR – D gününün gerçekleşen havası (sızıntılı) | Sadece üst sınır deneyi |
| RH_out_ort_aynigun | Üst sınır senaryosu | RH_out | D günü ortalama dış nem | % | HAYIR – D gününün gerçekleşen havası (sızıntılı) | Sadece üst sınır deneyi |
| RH_out_std_aynigun | Üst sınır senaryosu | RH_out | D günü dış nemin standart sapması (değişkenlik) | % | HAYIR – D gününün gerçekleşen havası (sızıntılı) | Sadece üst sınır deneyi |
| Windspeed_ort_aynigun | Üst sınır senaryosu | Windspeed | D günü ortalama rüzgâr hızı | m/s | HAYIR – D gününün gerçekleşen havası (sızıntılı) | Sadece üst sınır deneyi |
| Press_ort_aynigun | Üst sınır senaryosu | Press_mm_hg | D günü ortalama basınç | mm Hg | HAYIR – D gününün gerçekleşen havası (sızıntılı) | Sadece üst sınır deneyi |
| ic_dis_fark_aynigun | Üst sınır senaryosu | T1–T5, T7–T9, T_out | ort(iç sıcaklıklar) − ort(T_out), D | °C | HAYIR – D gününün gerçekleşen havası (sızıntılı) | Sadece üst sınır deneyi |
| HDD_aynigun | Üst sınır senaryosu | T_out | max(0, 18 − T_out_ort), D (ısıtma derece-gün) | °C·gün | HAYIR – D gününün gerçekleşen havası (sızıntılı) | Sadece üst sınır deneyi |

Ham kolonların sözleşmesi (birim, kaynak, beklenen aralık): [`outputs/veri_sozlesmesi.csv`](outputs/veri_sozlesmesi.csv).

### Ek C – Deney tablosu

CV = eğitim içinde 5 katlı TimeSeriesSplit; Doğr. = doğrulama dönemi (19 gün). Birleşik MAE = 5 katın değerlendirme günleri + doğrulama (94 gün). Üst sınır senaryosu sızıntılıdır ve seçime katılmamıştır. Eğitim süresi, en iyi ayarla eğitim setinin tamamında yeniden eğitme süresidir (makineye göre değişir). Test sonuçları Bölüm 10'da.

| Deney | Tür | Özellik sayısı | En iyi parametreler | Eğitim süresi (sn) | CV MAE ort. | CV MAE std | Doğr. MAE | Doğr. RMSE | Doğr. WAPE % | Doğr. ort. hata | Birleşik MAE (94 gün) | Yüksek gün MAE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline: dünkü tüketim (lag_1) | Baseline | 0 | — | 0.000 | 4.56 | 0.58 | 3.07 | 4.56 | 23.17 | 0.04 | 4.26 | 8.06 |
| Baseline: geçen hafta aynı gün (lag_7) | Baseline | 0 | — | 0.000 | 4.49 | 1.44 | 2.58 | 3.39 | 19.47 | 0.62 | 4.11 | 6.59 |
| Baseline: son 7 gün ortalaması | Baseline | 0 | — | 0.000 | 3.46 | 0.57 | 3.07 | 3.95 | 23.18 | 0.71 | 3.38 | 7.06 |
| Baseline: eğitim ortalaması | Baseline | 0 | — | 0.000 | 3.23 | 0.49 | 2.93 | 3.72 | 22.12 | 0.79 | 3.17 | 7.10 |
| Ridge | Model | 21 | {'alpha': 123.285} | 0.008 | 3.20 | 0.60 | 2.71 | 3.44 | 20.46 | 0.83 | 3.10 | 7.50 |
| Random Forest | Model | 21 | {'max_depth': 5, 'max_features': 0.33, 'min_samples_leaf': 10} | 0.189 | 3.25 | 0.47 | 2.79 | 3.47 | 21.09 | 0.83 | 3.15 | 7.23 |
| Ridge – Takvim | Özellik deneyi | 4 | {'alpha': 1000.0} | 0.006 | 3.23 | 0.49 | 2.94 | 3.73 | 22.21 | 0.80 | 3.18 | 7.12 |
| Ridge – Takvim + geçmiş | Özellik deneyi | 10 | {'alpha': 1000.0} | 0.010 | 3.23 | 0.49 | 2.90 | 3.69 | 21.91 | 0.81 | 3.17 | 7.11 |
| Ridge – Tümü, ay hariç | Özellik deneyi | 20 | {'alpha': 123.285} | 0.006 | 3.20 | 0.57 | 2.71 | 3.44 | 20.45 | 0.82 | 3.10 | 7.48 |
| Ridge – Tümü, aydınlatma hariç | Özellik deneyi | 20 | {'alpha': 123.285} | 0.008 | 3.20 | 0.58 | 2.71 | 3.43 | 20.47 | 0.85 | 3.10 | 7.45 |
| ÜST SINIR – Ridge + aynı gün hava (sızıntılı) | Üst sınır senaryosu | 31 | {'alpha': 351.119} | 0.009 | 3.18 | 0.53 | 2.71 | 3.49 | 20.48 | 0.66 | — | — |

### Ek D – Bütün tarih aralıkları

| Ne | Başlangıç | Bitiş | Gün |
|---|---|---|---|
| Ham veri | 11.01.2016 17:00 | 27.05.2016 18:00 | 138 takvim günü |
| Dışlanan kısmi günler | 11.01.2016 (%29) | 27.05.2016 (%76) | 2 |
| Geçerli günlük tablo | 12.01.2016 | 26.05.2016 | 136 |
| Geçmiş bilgisi eksik olduğu için çıkarılan | 12.01.2016 | 18.01.2016 | 7 |
| Modelleme tablosu | 19.01.2016 | 26.05.2016 | 129 |
| Eğitim | 19.01.2016 | 17.04.2016 | 90 |
| TimeSeriesSplit değerlendirme günleri (5 kat × 15) | 03.02.2016 | 17.04.2016 | 75 |
| Doğrulama | 18.04.2016 | 06.05.2016 | 19 |
| Final model eğitimi (eğitim + doğrulama) | 19.01.2016 | 06.05.2016 | 109 |
| Final test | 07.05.2016 | 26.05.2016 | 20 |
| Veri dönemindeki Belçika resmî tatilleri | 27–28.03, 01.05, 05.05, 15–16.05.2016 | | 6 |

### Ek E – Paket sürümleri

Raporun üretildiği ortam (`requirements.txt` ile aynı):

| Paket | Sürüm |
|---|---|
| Python | 3.12.10 |
| pandas | 3.1.1 |
| numpy | 2.5.4 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| holidays | 0.109 |
| jupyter | 1.1.1 |
| nbconvert | 7.17.2 |
| ipykernel | 7.4.0 |

### Ek F – Kabul kriterleri kontrol listesi

| Ödevin kabul kriteri | Durum | Kanıt |
|---|---|---|
| Günlük tabloda en az 90 geçerli kayıt ve tarih aralığı | ✅ | 136 geçerli gün, 12.01–26.05.2016; notebook'ta `assert` ile kontrol (Bölüm 5, Ek D) |
| Kaynak veri, DOI/lisans/atıf ve indirme bilgisi | ✅ | Bölüm 3; README; SHA-256 özeti |
| Günlük toplulaştırma, Wh→kWh dönüşümü ve kapsama doğrulandı | ✅ | Bölüm 5; toplamların eşitliği; Şekil 1 |
| Eksik, tekrar, aykırı ve fiziksel olarak şüpheli değerler raporlandı | ✅ | Bölüm 4; `veri_kalite_raporu.csv`; RH_6 sensör bulgusu |
| En az altı açıklamalı EDA görseli | ✅ | Şekil 2–8 (7 görsel) ve Şekil 1 (kapsama); her birinde bulgu ve operasyonel anlam (Bölüm 6) |
| En az üç zaman/geçmiş/hava-operasyon özellik grubu | ✅ | Takvim, geçmiş tüketim, hava-operasyon; türetilmiş HDD (Bölüm 7) |
| Her gecikmeli özelliğin sızıntı içermediği gösterildi | ✅ | Değer eşleşmesi, pencere ve bozma testleri (Bölüm 7) |
| Eğitim, doğrulama ve test kronolojik olarak ayrıldı | ✅ | Bölüm 8; Şekil 9; Ek D |
| Ön işleme yalnızca eğitim döneminde fit edildi | ✅ | Bütün ön işleme `Pipeline` içinde; her katta ve finalde yalnızca eğitim verisiyle (Bölüm 8) |
| Naive baseline, düzenlenmiş doğrusal model ve ağaç modeli karşılaştırıldı | ✅ | 4 baseline, Ridge, Random Forest (Bölüm 9, Ek C) |
| Hiperparametre araması doğrulama verisiyle sınırlı | ✅ | Arama yalnızca eğitim içinde TimeSeriesSplit ile; doğrulama ve test aramaya girmedi (Bölüm 9) |
| Final test yalnızca model seçimi bittikten sonra kullanıldı | ✅ | Tek seferlik test; diğer modeller testte çalıştırılmadı; test sonrası değişiklik yok (Bölüm 10) |
| MAE, RMSE, yüzde hata metriği ve baseline iyileşmesi | ✅ | MAE, RMSE, WAPE, ortalama hata ve % iyileşme (Bölüm 10) |
| Gerçek–tahmin, zaman içi hata ve hata dağılımı grafikleri | ✅ | Şekil 14; ayrıca Şekil 15–16 |
| En kötü beş hata ve yüksek/düşük tüketim dönemleri | ✅ | Bölüm 10 (en kötü 5, gün tipleri), Bölüm 11 |
| Özellik etkileri ve dört vaka; nedensellik iddiası yok | ✅ | Bölüm 11 (A–D vakaları), Bölüm 12 (katsayılar, permutation importance) |
| Sonuçlar tesis operasyonuna, veri kalitesine ve karar sınırlarına bağlandı | ✅ | Bölüm 13 (yönetici sayfası, K1–K4, izleme, sınırlılıklar) |
| Rapor temiz bir ortamda yeniden üretilebilir | ✅ | Ek A; repo sıfırdan klonlanıp yeni sanal ortamda `requirements.txt` ile çalıştırıldı, notebook hatasız tamamlandı |

### Ek G – Yapay zekâ kullanımı

Kod ve analizde Claude (Anthropic'in yapay zekâ asistanı) ile birlikte çalışılmıştır; tüm kararlar ve yorumlar tarafımdan incelenmiştir.
