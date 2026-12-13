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
Notebook'lar standart kütüphaneler (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`) ile hazırlanmıştır. Yerelde CSV bulunmazsa veriyi doğrudan bu GitHub reposundan otomatik olarak okur. Sonuçların birebir tekrarlanabilmesi için her notebook'un ilk hücresinde `scikit-learn==1.7.2` sürüm kontrolü bulunur; Colab'da farklı sürüm kuruluysa ilk hücre `1.7.2`'yi kurar, ardından çalışma zamanını yeniden başlatıp (Restart Runtime) **Run All** ile çalıştırabilirsiniz.

## Özet Sonuçlar

### 1. Sınıflandırma (`primary_genre` — 6 Sınıf, 5-Katlı Stratified CV)
| Model | CV (Macro F1) | Eğitim (Macro F1 / Acc) | Test (Macro F1 / Acc) |
| :--- | :---: | :---: | :---: |
| Baseline (`DummyClassifier`) | 0.0673 | 0.0673 / 0.2529 | 0.0672 / 0.2524 |
| Logistic Regression (`C=0.2`) | 0.2790 | 0.2965 / 0.3131 | 0.3064 / 0.3267 |
| **Random Forest (`depth=10, leaf=5`)** | **0.3349** | 0.6226 / 0.6186 | **0.3356** / 0.3634 |
| ANN (`MLPClassifier (128,64), relu`) | 0.3317 | 0.3576 / 0.4322 | 0.3134 / **0.3832** |

### 2. Regresyon (`vote_average`, `vote_count >= 10` — 5-Katlı KFold CV)
| Model | CV RMSE | Eğitim (MAE / RMSE / $R^2$) | Test (MAE / RMSE / $R^2$ / MAPE) |
| :--- | :---: | :---: | :---: |
| Baseline (`DummyRegressor`) | 0.8947 | 0.7036 / 0.8948 / 0.0000 | 0.7004 / 0.8866 / -0.0006 / %11.87 |
| Ridge Regression (`alpha=10`) | 0.7310 | 0.5631 / 0.7251 / 0.3432 | 0.5554 / 0.7135 / 0.3520 / %9.43 |
| Random Forest (`d=14, leaf=5`) | 0.6941 | 0.3510 / 0.4728 / 0.7208 | 0.5040 / 0.6605 / 0.4447 / %8.60 |
| **Gradient Boosting (`lr=0.03, d=4, n=300`)** | **0.6904** | 0.4356 / 0.5635 / 0.6033 | **0.5040 / 0.6582 / 0.4486 / %8.56** |

### 3. Kümeleme (Hedefler Hariç, Ölçeklenmiş K-Means, $k=3$, Silhouette = `0.2828`)
* **Küme 0 (627 film):** Eski / Klasik ve Uzun Filmler (ort. yıl `1980`, süre `124 dk`, ort. bütçe `\$18.2M`, ort. hasılat `\$84.2M`)
* **Küme 1 (2.726 film):** Yeni Dönem, Büyük Bütçeli Ana Akım Filmler (ort. yıl `2006`, bütçe `\$45.1M`, hasılat `\$125.0M`, popülerlik `30.6`)
* **Küme 2 (1.450 film):** Bütçe/Hasılat Bilgisi Eksik Olan ve Düşük Bütçeli Filmler (ort. yıl `2005`, bütçe `\$3.5M`, popülerlik `4.3`, süre `99 dk`; filmlerin `%66.8`'inde bütçe, `%85.9`'unda hasılat `0` girilmiş)
