# El Yazısı Rapor Hazırlık Notları (BMM4111)

> **Teslim Hatırlatması:** Tüm sayfalar sıralı numaralı, okunaklı el yazısı, CamScanner PDF adı: `OgrenciNo_Ad_Soyad_ML_F26.pdf` (Türkçe karakter ve boşluksuz) + asıl kâğıtların elden teslimi.

## 1. Kapak / İlk Sayfa Bilgileri
- Öğrenci Ad Soyad / Numara:
- Ders: BMM4111 Makine Öğrenmesi
- Teslim Tarihi: 20 Aralık 2026
- Veri Seti: TMDB 5000 Movie Metadata (`tmdb_5000_movies.csv`)

## 2. Veri Tanıma ve EDA Bulguları
- **Satır / Sütun sayısı:** 4.803 satır, 20 sütun (4 `int64`, 3 `float64`, 13 `object`); tekrarlayan satır ve `id` sayısı: **0**.
- **Gerçek `NaN` eksik değerler:** `homepage` (3.091 / %64.36), `tagline` (844 / %17.57), `overview` (3), `runtime` (2), `release_date` (1).
- **`0` olarak kodlanmış gizli eksikler:** `budget == 0` (1.037 / %21.59), `revenue == 0` (1.427 / %29.71), `runtime == 0` (35 / %0.73), `vote_count == 0` (62 / %1.29), `vote_average == 0` (63 / %1.31).
- **`genres` JSON alanı ve `primary_genre` dağılımı:** 28 filmde `genres` boş (`[]`). 20 benzersiz ilk tür var; ilk 5 tür (`Drama` 1.207, `Comedy` 1.042, `Action` 754, `Adventure` 339, `Horror` 300) verinin **%75.83**'ünü oluşturuyor. Nadir sınıflar (`Foreign` 2, `TV Movie` 4 vb.) 5-fold CV için yetersiz olduğundan ilk 5 tür + `Other` (**6 sınıf**) yapısına geçildi.
- **Aykırı değer gözlemleri (IQR, >0):** `budget` (%6.51, medyan \$23M, max \$380M), `revenue` (%8.86, medyan \$51.75M, max \$2.79B), `runtime` (%3.08, medyan 104 dk), `popularity` (%5.73), `vote_count` (%10.49). Sağa çarpık dağılımlar nedeniyle `RobustScaler` tercih edildi.
- **Grafikler:** `eda_primary_genre.png`, `eda_numeric_distributions.png`, `eda_correlation.png`.

## 3. Veri Sızıntısı (Data Leakage) ve Deney Tasarımı
- **Görevler arası hedef izolasyonu:**
  - *Sınıflandırma (`primary_genre`):* `genres` (ve türevleri) + regresyon hedefi `vote_average` + `vote_count` tamamen çıkarıldı.
  - *Regresyon (`vote_average`):* `vote_average` + `genres`/`primary_genre` + `vote_count` çıkarıldı; yapay 0 ve çok düşük oylu gürültüleri engellemek için `vote_count >= 10` filtresi uygulandı (4.392 film).
  - *Kümeleme:* Hem `vote_average` hem `genres`/`primary_genre` tamamen çıkarıldı.
- **Ön işleme ve bölme:** Önce `train_test_split(test_size=0.2, random_state=42)` (sınıflandırmada `stratify=y`). `0 -> NaN` işaretlemesi satır içi sabit kural olarak yapılır; ancak `SimpleImputer`, `OneHotEncoder(min_frequency=15, handle_unknown="ignore")` ve `RobustScaler` yalnızca `ColumnTransformer + Pipeline` içinde eğitim setinde `fit`, test setinde `transform` edilir.
- **Sabitlenen `random_state`:** `42` (tüm bölme, CV ve model adımlarında).

## 4. Görev 1 — Sınıflandırma Sonuçları
- **Veri & Bölme:** 4.775 film (28 boş `genres` çıkarıldı), 13 bağımsız özellik (`genres`, `vote_average`, `vote_count` hariç), 6 sınıf (`Drama`, `Comedy`, `Action`, `Adventure`, `Horror`, `Other`), %80/%20 `stratify=y`, `random_state=42`, 5-katlı `StratifiedKFold`.
- **ANN Mimari Denemeleri (`MLPClassifier`, `early_stopping=True`):** `(128, 64) + relu + alpha=1e-4` (CV Macro F1: `0.3317`) > `(128, 64) + tanh` (`0.3226`) > `(64, 32) + relu` (`0.3060`).
- **Grafik:** `reports/figures/clf_confusion_matrix.png` (CV'ye göre seçilen en iyi model: Random Forest; Test Precision macro `0.3467`, Recall macro `0.3682`, Macro F1 `0.3465`, Accuracy `0.3770`).

| Model | CV (Macro F1) | Eğitim (Macro F1 / Acc) | Test (Macro F1 / Acc) | Yorum |
| :--- | :---: | :---: | :---: | :--- |
| Baseline (`DummyClassifier`) | 0.0673 | 0.0673 / 0.2529 | 0.0672 / 0.2524 | Yalnızca en sık sınıf (`Drama`) tahmini; referans alt sınır |
| Logistic Regression (`C=0.2`) | 0.2790 | 0.2965 / 0.3131 | 0.3064 / 0.3267 | Overfitting yok; doğrusal sınır 6 tür için sınırlı kalıyor |
| Random Forest (`300 ağaç, min_leaf=5`) | **0.3433** | 0.7901 / 0.7838 | **0.3465** / 0.3770 | CV ve Test Macro F1'de en iyi; ancak eğitim-test farkı overfitting gösteriyor |
| ANN (`MLPClassifier (128,64), relu`) | 0.3317 | 0.3576 / 0.4322 | 0.3134 / **0.3832** | `early_stopping` ile düşük overfitting; en yüksek Test Accuracy |

## 5. Görev 2 — Regresyon Sonuçları
| Model | CV | Eğitim (MAE / RMSE / $R^2$) | Test (MAE / RMSE / $R^2$) | Yorum |
| :--- | :---: | :---: | :---: | :--- |
| Baseline (`DummyRegressor`) | | | | |
| Model 1 | | | | |
| Model 2 | | | | |

## 6. Görev 3 — Kümeleme Sonuçları
- Kullanılan ölçeklenmiş özellikler (hedefler hariç):
- Küme sayısı ($k$) gerekçesi (Elbow / Silhouette):
- Kümelerin film özellikleri açısından yorumu:

## 7. Genel Değerlendirme ve GitHub Linki
- Kendi cümlelerinle genel sonuç:
- GitHub Repo: `https://github.com/gizemmct/film-tmdb-ml`
