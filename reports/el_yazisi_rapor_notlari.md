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
- **Grafik:** `reports/figures/clf_confusion_matrix.png` (CV'ye göre seçilen en iyi model: Random Forest `max_depth=10, min_samples_leaf=5`; Test Precision macro `0.3461`, Recall macro `0.3695`, Macro F1 `0.3356`, Accuracy `0.3634`).

| Model | CV (Macro F1) | Eğitim (Macro F1 / Acc) | Test (Macro F1 / Acc) | Yorum |
| :--- | :---: | :---: | :---: | :--- |
| Baseline (`DummyClassifier`) | 0.0673 | 0.0673 / 0.2529 | 0.0672 / 0.2524 | Yalnızca en sık sınıf (`Drama`) tahmini; referans alt sınır |
| Logistic Regression (`C=0.2`) | 0.2790 | 0.2965 / 0.3131 | 0.3064 / 0.3267 | Overfitting yok; doğrusal sınır 6 tür için sınırlı kalıyor |
| Random Forest (`300 ağaç, depth=10, leaf=5`) | **0.3349** | 0.6226 / 0.6186 | **0.3356** / 0.3634 | CV ve Test Macro F1'de en iyi; derinlik kısıtı ile overfitting `0.79`'dan `0.62`'ye düşürüldü, CV–Test uyumlu |
| ANN (`MLPClassifier (128,64), relu`) | 0.3317 | 0.3576 / 0.4322 | 0.3134 / **0.3832** | `early_stopping` ile en düşük overfitting; en yüksek Test Accuracy |

## 5. Görev 2 — Regresyon Sonuçları
- **Veri & Bölme:** 4.392 film (`vote_count >= 10`, `vote_average` ort `6.227`, min `1.9`, max `8.5`), 16 bağımsız özellik (`genres`, `primary_genre`, `vote_count` kesinlikle hariç), %80/%20 bölme (3.513 eğitim / 879 test), `random_state=42`, 5-katlı `KFold` CV (`neg_root_mean_squared_error`).
- **CV RMSE ile Seçilen En İyi Model:** `GradientBoostingRegressor` (`learning_rate=0.03`, `max_depth=4`, `n_estimators=300`, `subsample=0.8`).
- **En Etkili Özellikler:** `runtime` (%27.7), `popularity` (%22.7), `budget` (%13.3), `release_year` (%9.7), `num_keywords` (%6.5), `revenue` (%5.4).
- **Grafik:** `reports/figures/reg_actual_vs_pred.png` (Gerçek vs. Tahmin + Hata/Residual dağılımı).

| Model | CV RMSE | Eğitim (MAE / MSE / RMSE / $R^2$) | Test (MAE / MSE / RMSE / $R^2$ / MAPE) | Yorum |
| :--- | :---: | :---: | :---: | :--- |
| Baseline (`DummyRegressor`) | 0.8947 | 0.7036 / 0.8006 / 0.8948 / 0.0000 | 0.7004 / 0.7860 / 0.8866 / -0.0006 / %11.87 | Sabit ortalama tahmini; referans alt sınır |
| Ridge Regression (`alpha=10.0`) | 0.7310 | 0.5631 / 0.5258 / 0.7251 / 0.3432 | 0.5554 / 0.5091 / 0.7135 / 0.3520 / %9.43 | Overfitting yok; doğrusal ilişki %35 varyans açıklıyor |
| Random Forest (`depth=14, leaf=5`) | 0.6941 | 0.3510 / 0.2235 / 0.4728 / 0.7208 | 0.5040 / 0.4362 / 0.6605 / 0.4447 / %8.60 | Güçlü test skoru ama eğitim-test farkında orta düzey overfitting |
| **Gradient Boosting (`lr=0.03, d=4, n=300, sub=0.8`)** | **0.6904** | 0.4356 / 0.3176 / 0.5635 / 0.6033 | **0.5040 / 0.4332 / 0.6582 / 0.4486 / %8.56** | **En iyi CV & Test skoru; RF'ye göre daha az overfitting, ±0.50 puan MAE** |

## 6. Görev 3 — Kümeleme Sonuçları
- **Kullanılan ölçeklenmiş özellikler (hedefler hariç — 7 özellik, 4.803 film):** `budget_log`, `revenue_log`, `popularity_log`, `runtime`, `release_year`, `num_companies`, `num_keywords_log` (`SimpleImputer(median)` + `StandardScaler`). `vote_average`, `vote_count`, `genres` ve `primary_genre` **tamamen çıkarıldı**.
- **Küme sayısı ($k$) gerekçesi (Elbow & Silhouette, `KMeans`, `random_state=42`):**
  - $k=2$: Inertia `22,966.5`, Silhouette `0.3362` (çok kaba ikili ayrım)
  - **$k=3$ (Seçilen):** Inertia `20,014.6` (Elbow kırılımı), Silhouette **`0.2828`**
  - $k=4$: Silhouette `0.2039`'a keskin düşüş gösterip $k=4..10$ boyunca `~0.19–0.21` bandında yataylaşıyor. Bu nedenle hem istatistiksel ayrışma hem yorumlanabilirlik açısından **$k=3$** seçildi.
- **Grafikler:** `reports/figures/cluster_elbow_silhouette.png`, `reports/figures/cluster_pca.png`.
- **Kümelerin film özellikleri açısından yorumu:**
  - **Küme 0 — Klasik & Uzun Dönem Yapımları (627 film):** Ort. yıl `1979.7`, en uzun süre (`123.9 dk`), ort. bütçe `\$18.2M`, ort. hasılat `\$84.2M`, popülerlik `21.5`, en yüksek anahtar kelime sayısı (`10.4`). *(Örn: The Godfather, Forrest Gump, The Shawshank Redemption)*
  - **Küme 1 — Modern Yüksek Bütçeli Ana Akım / Gişe Filmleri (2.726 film):** Ort. yıl `2006.4`, en yüksek bütçe (`\$45.1M`, medyan `\$30M`) ve hasılat (`\$125.0M`), en yüksek popülerlik (`30.6`), en çok yapım şirketi (`3.63`). *(Örn: Interstellar, Deadpool, Guardians of the Galaxy, Minions)*
  - **Küme 2 — Bütçe/Hasılat Bilgisi Eksik Olan ve Düşük Bütçeli Filmler (1.450 film):** Ort. yıl `2004.9`, bütçesi `0` girilen oran `%66.8`, hasılatı `0` girilen oran `%85.9`, bütçesi girilmiş 481 filmin medyan bütçesi `\$5.0M`, en düşük popülerlik (`4.3`), en kısa süre (`99.3 dk`). *(Örn: I Origins, The Man from Earth, The Others)*

## 7. Genel Değerlendirme ve GitHub Linki
- **Kendi cümlelerinle genel sonuç (taslak fikirler — kendi ifadelerinle el yazısına aktar):**
  - TMDB 5000 veri setinde `0` olarak kodlanmış gizli eksik verilerin (`budget`, `revenue`, `runtime`) ve yapay `0.0` puanlı (`vote_count == 0`) kayıtların EDA aşamasında tespit edilmesi tüm modellerin sağlığını doğrudan belirledi.
  - Sızıntısız `Pipeline + ColumnTransformer` ve görevler arası kesin hedef izolasyonu sayesinde gerçekçi ve savunulabilir sonuçlar elde edildi: sınıflandırmada derinlik kısıtlı Random Forest (`Test Macro F1: 0.3356`) ve `early_stopping` ile ANN (`Test Accuracy: 0.3832`); regresyonda Gradient Boosting (`Test RMSE: 0.6582`, `MAE: 0.5040`, `$R^2$: 0.4486`, `MAPE: %8.56`); kümelemede ise hedefsiz K-Means ($k=3$) ile sinema endüstrisine uygun üç net film profili çıkarıldı.
- **GitHub Repo:** `https://github.com/gizemmct/film-tmdb-ml`
