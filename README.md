# film-tmdb-ml

**Balıkesir Üniversitesi — BMM4111 Makine Öğrenmesi Dönem Ödevi**  
**Veri Seti:** [TMDB 5000 Movie Dataset (Kaggle)](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) (`tmdb_5000_movies.csv`)

## Proje Özeti
Bu çalışmada TMDB 5000 film veri seti üzerinde veri sızıntısı (data leakage) olmadan üç ayrı makine öğrenmesi görevi gerçekleştirilmektedir:
1. **Sınıflandırma:** Film ana türü (`primary_genre`) tahmini (Baseline + en az 2 model, biri ANN)
2. **Regresyon:** Film ortalama puanı (`vote_average`) tahmini (Baseline + en az 2 model)
3. **Kümeleme:** Hedef değişkenler tamamen çıkarılarak gözetimsiz film profili kümelemesi

## Klasör Yapısı
```text
film-tmdb-ml/
├── data/
│   ├── README.md                  # Veri seti indirme talimatı
│   └── raw/                       # tmdb_5000_movies.csv
├── notebooks/
│   ├── 01_eda.ipynb               # Veri keşfi, eksik/0 değerler, aykırı değerler ve sızıntı analizi
│   ├── 02_siniflandirma.ipynb     # Sınıflandırma (CV, Baseline + 2+ model, ANN)
│   ├── 03_regresyon.ipynb         # Regresyon (CV, Baseline + 2+ model)
│   └── 04_kumeleme.ipynb          # Gözetimsiz kümeleme (Elbow/Silhouette + yorumlama)
├── reports/
│   ├── figures/                   # Grafikler (Confusion Matrix, Gerçek-Tahmin, Elbow/Silhouette)
│   └── el_yazisi_rapor_notlari.md # El yazısı rapor için notlar ve özet tablolar
├── requirements.txt
└── README.md
```

## Kurulum ve Çalıştırma

### VS Code (Yerel Ortam)
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Ardından `data/raw/tmdb_5000_movies.csv` dosyasını yerleştirip `notebooks/` altındaki dosyaları sırayla çalıştırabilirsiniz.

### Google Colab
Notebook'lar standart kütüphaneler (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`) ve göreceli dosya yolları ile hazırlanmıştır. `tmdb_5000_movies.csv` dosyasını Colab ortamına yükleyerek doğrudan çalıştırabilirsiniz.

## Sonuçlar
*(Deneyler tamamlandıkça doldurulacaktır.)*
