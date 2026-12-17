# Akıllı Ofis Enerji Planlama ve Tüketim Tahmin Sistemi

> **Durum:** Tamamlandı. Rapor ve notebook teslime hazırdır.

Geçmiş ölçümlerden yararlanarak **ertesi günün elektrik tüketimini (kWh)** tahmin eden ve tahmin sonuçlarını teknik ve operasyonel açıdan açıklayan bir analiz çalışması.

Sistem otomatik ekipman kontrolü yapmaz ve nihai işletme kararı vermez. Çıktı, tesis yöneticisinin ertesi güne hazırlanmasını destekleyen analitik bir tahmin raporudur.

📄 **Proje raporu:** [RAPOR.md](RAPOR.md): 14 bölüm, agent geçiş planı ve ekler (çalıştırma talimatı, veri sözlüğü, deney tablosu, tarih aralıkları, paket sürümleri)
📓 **Analiz:** [notebooks/enerji_tahmini.ipynb](notebooks/enerji_tahmini.ipynb)

## Kısaca sonuçlar

| | |
|---|---|
| Günlük veri | 136 geçerli gün (12.01–26.05.2016); modellemede 129 gün |
| Bölme | Eğitim 90 / doğrulama 19 / test 20 gün (kronolojik) |
| Seçilen model | Ridge (20 özellik, `alpha` ≈ 123); test öncesi 94 günde çoklu ölçütle seçildi |
| Final test | MAE 3,73 kWh, RMSE 4,49 kWh, WAPE %27,3 |
| Baseline'a göre | Dünkü tüketim kuralından %11 iyi; son 7 gün ortalamasından %13 kötü |
| Operasyonel öneri | Ana sayı = son 7 gün ortalaması ± 5,4 kWh; model pilotta "deneysel"; veri kalitesi kapıları ve haftalık izleme |

## Yapay zekâ kullanımı

Kod ve analizde Claude (Anthropic'in yapay zekâ asistanı) ile birlikte çalışılmıştır; tüm kararlar ve yorumlar tarafımdan incelenmiştir.

## Veri kaynağı

| Alan | Bilgi |
|---|---|
| Veri seti | Appliances Energy Prediction |
| Yayıncı | UCI Machine Learning Repository |
| DOI | [10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G) |
| Lisans | CC BY 4.0 |
| Dosya | `data/raw/energydata_complete.csv` |
| İndirme tarihi | 19 Kasım 2026 |
| SHA-256 | `2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d` |

**Atıf (UCI'nin önerdiği):** Candanedo, L. (2017). *Appliances Energy Prediction* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VC8G

**Tanıtım makalesi:** Candanedo, L. M., Feldheim, V., & Deramaix, D. (2017). *Data driven prediction models of energy use of appliances in a low-energy house.* Energy and Buildings, 140, 81–97.

> **Kapsam notu:** Ödev senaryosu bir ofis binasıdır; veri seti ise Belçika'daki düşük enerjili bir konuttan toplanmıştır. Dış hava verisi Chièvres Havalimanı istasyonundan gelir. Veride çalışan sayısı, doluluk gibi ofis değişkenleri yoktur ve eklenmemiştir.

## Klasör yapısı

```
enerji-tahmini/
├── README.md                  # Bu dosya: özet, kurulum, çalıştırma
├── RAPOR.md                   # 14 bölümlü proje raporu
├── requirements.txt           # Sabitlenmiş paket sürümleri
├── data/
│   └── raw/                   # Ham UCI verisi (değiştirilmez)
├── notebooks/
│   └── enerji_tahmini.ipynb   # Tüm analiz (Türkçe açıklamalı)
├── figures/                   # Notebook'un ürettiği grafikler
└── outputs/                   # Günlük tablo, veri sözlüğü, deney tablosu
```

## Kurulum ve çalıştırma

Python 3.12 ile test edilmiştir.

```bash
git clone https://github.com/besturkmen/enerji-tahmini.git
cd enerji-tahmini
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/enerji_tahmini.ipynb
```

> **Windows notu:** `jupyter` paketinin bazı dosyaları çok derin klasörlerde durur. Repo'yu kısa bir yola klonlayın (ör. `C:\projeler\enerji-tahmini`); aksi hâlde `pip install` Windows'un 260 karakterlik yol sınırına takılabilir.

Veri dosyası repoda bulunmaktadır. Elle indirmek isterseniz:
[UCI – Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) adresindeki zip dosyasından `energydata_complete.csv` dosyasını `data/raw/` klasörüne koyun.
