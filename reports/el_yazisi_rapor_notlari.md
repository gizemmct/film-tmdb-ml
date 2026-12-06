# El Yazısı Rapor Hazırlık Notları (BMM4111)

> **Teslim Hatırlatması:** Tüm sayfalar sıralı numaralı, okunaklı el yazısı, CamScanner PDF adı: `OgrenciNo_Ad_Soyad_ML_F26.pdf` (Türkçe karakter ve boşluksuz) + asıl kâğıtların elden teslimi.

## 1. Kapak / İlk Sayfa Bilgileri
- Öğrenci Ad Soyad / Numara:
- Ders: BMM4111 Makine Öğrenmesi
- Teslim Tarihi: 20 Aralık 2026
- Veri Seti: TMDB 5000 Movie Metadata (`tmdb_5000_movies.csv`)

## 2. Veri Tanıma ve EDA Bulguları
- Satır / Sütun sayısı:
- Eksik değerler ve `0` gelen `budget`, `revenue`, `runtime` kayıtları:
- `genres` JSON alanı ve `primary_genre` dağılımı:
- Aykırı değer gözlemleri:

## 3. Veri Sızıntısı (Data Leakage) ve Deney Tasarımı
- Görevler arası hedef izolasyonu:
- `train_test_split` + `Pipeline` / `ColumnTransformer` kullanımı:
- Sabitlenen `random_state` değeri:

## 4. Görev 1 — Sınıflandırma Sonuçları
| Model | CV (Macro F1) | Eğitim | Test | Yorum |
| :--- | :---: | :---: | :---: | :--- |
| Baseline (`DummyClassifier`) | | | | |
| Model 1 | | | | |
| Model 2 (ANN - `MLPClassifier`) | | | | |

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
