# Proje Mimarisi ve Ödev Yol Haritası — `film-tmdb-ml`

**Üniversite / Ders:** Balıkesir Üniversitesi — BMM4111 Makine Öğrenmesi Dönem Ödevi  
**Veri Seti:** TMDB 5000 Movie Metadata (`tmdb_5000_movies.csv` — 4.803 satır, 20 özellik)  
**Teslim Tarihi:** 20 Aralık 2026  
**GitHub Deposu:** `https://github.com/gizemmct/film-tmdb-ml` (Public)

---

## 1. Genel Mimari ve Veri Akışı

Bu proje bir web servisi değil, **tekrar çalıştırılabilir, veri sızıntısından arındırılmış (leak-free), VS Code ve Google Colab uyumlu** bir deneysel makine öğrenmesi çalışmasıdır.

```mermaid
flowchart TD
    A["Ham Veri: data/raw/tmdb_5000_movies.csv (4.803 satir, 20 sutun)"] --> B["01_eda.ipynb: EDA, Eksik/0 Analizi, JSON genres, Aykiri Degerler"]
    B --> C{"Hedef ve Sizinti Izolasyonu"}

    C --> D1["Gorev 1: Siniflandirma (02_siniflandirma.ipynb)"]
    C --> D2["Gorev 2: Regresyon (03_regresyon.ipynb)"]
    C --> D3["Gorev 3: Kumeleme (04_kumeleme.ipynb)"]

    D1 --> E1["train_test_split (stratify=y, rs=42) -> Pipeline + StratifiedKFold CV"]
    D2 --> E2["train_test_split (rs=42) -> Pipeline + KFold CV"]
    D3 --> E3["Hedefler Cikarilir -> Imputer + Log1p + RobustScaler -> KMeans"]

    E1 --> F1["Baseline + LR + RF + ANN (MLP) -> Macro F1, Acc, Confusion Matrix"]
    E2 --> F2["Baseline + Ridge + RF + GB/MLP -> MAE, MSE, RMSE, R2, MAPE, Gercek-Tahmin"]
    E3 --> F3["Elbow & Silhouette ile k Secimi -> Kume Profili Yorumlama"]

    F1 --> G["reports/figures/ + reports/el_yazisi_rapor_notlari.md + README.md"]
    F2 --> G
    F3 --> G
    G --> H["GitHub Public Repo + El Yazisi Rapor (CamScanner PDF + Elden) + 3-5 dk Savunma"]
```

---

## 2. Kullanılacak Teknolojiler, Kütüphaneler ve Araçlar

| Katman | Araç / Kütüphane | Neden Kullanıyoruz? |
| :--- | :--- | :--- |
| **Geliştirme Ortamı** | VS Code + Python 3.10 (`.venv`) | Yerelde düzenli geliştirme, bağımlılık izolasyonu, kolay hata ayıklama ve Git yönetimi. |
| **Taşınabilirlik** | Google Colab Uyumlu `.ipynb` + `requirements.txt` | Değerlendirici/jüri GitHub'daki notebook'ları harici servis kurmadan tek tıkla çalıştırabilsin diye. |
| **Veri İşleme** | `pandas`, `numpy`, `json` | CSV okuma, JSON alanlarını (`genres`, `keywords`, `production_companies` vb.) ayrıştırma, eksik/0 yönetimi. |
| **Ön İşleme & Sızıntı Engeli** | `scikit-learn` (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `FunctionTransformer`, `RobustScaler`, `OneHotEncoder`, `LabelEncoder`) | Tüm `fit` işlemlerini yalnızca eğitim verisinde ve CV katmanları içinde izole tutmak için. |
| **Modelleme & CV** | `scikit-learn` (`StratifiedKFold`, `KFold`, `GridSearchCV`, `Dummy*`, `LogisticRegression`, `RandomForest*`, `MLPClassifier`, `Ridge`, `GradientBoosting*`, `KMeans`) | Standart, tekrarlanabilir (`random_state=42`) ve Colab'da hazır çalışan modelleme ekosistemi. |
| **Görselleştirme** | `matplotlib`, `seaborn` | EDA dağılımları, korelasyon haritası, Confusion Matrix, Gerçek–Tahmin ve Elbow/Silhouette grafikleri. |
| **Sürüm Kontrolü** | Git & GitHub (Public Repo) | Kodların, grafiklerin ve dokümantasyonun düzenli teslimi. |
| **Rapor & Teslim** | El yazısı + CamScanner (`OgrenciNo_Ad_Soyad_ML_F26.pdf`) | Ödev yönergesindeki Teams PDF yükleme ve elden teslim şartı. |

> **Mimari Karar (PostgreSQL ve Docker Neden Yok?):** Veri seti statik tek bir CSV (4.803 satır) olduğu ve Colab uyumluluğu istendiği için PostgreSQL ve Docker gereksiz karmaşıklık yaratır; `.venv` + `requirements.txt` bu proje için en doğru ve pratik mimaridir.

---

## 3. Klasör ve Dosya Mimarisi

```text
film-tmdb-ml/
├── README.md                          # Proje özeti, kurulum, Colab yönergesi ve sonuç tabloları
├── requirements.txt                   # Temel Python bağımlılıkları
├── .gitignore                         # .venv/, data/raw/*.csv, cache ve IDE dosyaları
├── data/
│   ├── README.md                      # Kaggle indirme linki ve yerleştirme talimatı
│   └── raw/                           # Yerelde tmdb_5000_movies.csv (GitHub'a gönderilmez)
├── notebooks/
│   ├── 01_eda.ipynb                   # [TAMAMLANDI] Veri keşfi, eksik/0/aykırı değer ve sızıntı analizi
│   ├── 02_siniflandirma.ipynb         # [TAMAMLANDI] Görev 1: Sınıflandırma (Baseline + LR + RF + ANN)
│   ├── 03_regresyon.ipynb             # [TAMAMLANDI] Görev 2: Regresyon (vote_average tahmini)
│   └── 04_kumeleme.ipynb              # [TAMAMLANDI] Görev 3: Kümeleme (hedefsiz, Elbow & Silhouette)
└── reports/
    ├── proje_mimarisi.md              # Bu mimari ve yol haritası belgesi
    ├── el_yazisi_rapor_notlari.md     # El yazısı rapora aktarılacak tüm metrikler ve tablolar
    └── figures/                       # Tüm grafik çıktıları (.png)
```

---

## 4. Veri Sızıntısı (Data Leakage) Önleme ve Sütun İzolasyonu

Ödevin en kritik değerlendirme kriteri **sızıntısız deney tasarımıdır**. Uygulanan kesin kurallar:

### A. Sütun Rol Haritası
* **Çıkarılan Kimlik / Serbest Metin / Sabit Sütunlar:** `id`, `title`, `original_title`, `overview`, `status` (%99.8 `Released`).
* **Varlık Bayrağına Çevrilenler:** `homepage` → `has_homepage` (0/1), `tagline` → `has_tagline` (0/1).
* **Ortak Bağımsız Özellik Havuzu (13 Özellik):**
  * Sayısal (sağa çarpık, `0 -> NaN` + `log1p` + `RobustScaler`): `budget`, `revenue`, `popularity`
  * Sayısal (`0 -> NaN` yalnızca `runtime` için + `RobustScaler`): `runtime`, `release_year`, `release_month`, `num_companies`, `num_countries`, `num_languages`, `num_keywords`, `has_homepage`, `has_tagline`
  * Kategorik (`OneHotEncoder(min_frequency=15, handle_unknown="ignore")`): `original_language`

### B. Görevler Arası Hedef İzolasyonu

| Görev | Hedef ($y$) | Kesinlikle Dışlanan Sütunlar | Veri Filtresi |
| :--- | :--- | :--- | :--- |
| **1. Sınıflandırma** | `primary_genre` (ilk 5 tür + `Other` → 6 sınıf) | `genres` ve tüm türevleri + **`vote_average`** + `vote_count` | Boş `genres` olan 28 film çıkarılır (**4.775 film**) |
| **2. Regresyon** | `vote_average` | `vote_average` + **`genres` / `primary_genre`** + `vote_count` | Yapay `0.0` ve çok düşük oylu gürültüler için `vote_count >= 10` (**4.392 film**) |
| **3. Kümeleme** | *Yok (Gözetimsiz)* | **Hem `vote_average` hem `genres` / `primary_genre`** tamamen çıkarılır | Bağımsız film özellikleri ölçeklenir; çıkarılan hedefler algoritmaya **asla** girmez |

### C. Ön İşleme ve Bölme Kuralları
1. **Önce Bölme:** `train_test_split(test_size=0.20, random_state=42)` (sınıflandırmada `stratify=y`).
2. **Eğitimde `fit`, Testte `transform`:** `SimpleImputer(median/most_frequent)`, `log1p`, `RobustScaler`, `OneHotEncoder` ve `LabelEncoder` yalnızca `Pipeline`/`ColumnTransformer` içinde eğitim setinde `fit` edilir.
3. **CV İçinde İzolasyon:** `GridSearchCV` / `cross_val_score` her fold'da ön işlemeyi sıfırdan `fit` eder.
4. **Tekrarlanabilirlik:** Tüm bölme, CV ve modellerde `random_state=42` sabitlenir.

---

## 5. Ödev Kapsamındaki 4 Aşama ve Kullanılacak Modeller / Metrikler

### Aşama 1 — EDA (`01_eda.ipynb`) — *Tamamlandı*
* **Yapılanlar:** 4.803×20 veri yapısı, tekrar kontrolü (0), gerçek `NaN` ve gizli `0` değerleri (`budget` %21.59, `revenue` %29.71, `runtime` %0.73), `vote_count` eşik analizi, `genres` JSON ayrıştırma ve sınıf dengesizliği, IQR aykırı değer analizi, korelasyon matrisi.
* **Çıktılar:** `eda_primary_genre.png`, `eda_numeric_distributions.png`, `eda_correlation.png`.

### Aşama 2 — Görev 1: Sınıflandırma (`02_siniflandirma.ipynb`) — *Tamamlandı*
* **Modeller:**
  1. **Baseline:** `DummyClassifier(strategy="most_frequent")`
  2. **Model 1:** `LogisticRegression(class_weight="balanced")` (`C` araması)
  3. **Model 2:** `RandomForestClassifier(class_weight="balanced")` (`n_estimators`, `max_depth`, `min_samples_leaf` araması)
  4. **Model 3 (ANN):** `MLPClassifier(early_stopping=True)` — mimari `(64,)`, `(128, 64)`, `(64, 32)`, aktivasyon `relu`/`tanh`, `alpha` `1e-4`/`1e-2` denemeleri.
* **Değerlendirme:** 5-katlı `StratifiedKFold`, Accuracy, Precision (macro), Recall (macro), Macro F1, Confusion Matrix (`clf_confusion_matrix.png`) ve `Model | CV | Eğitim | Test | Yorum` tablosu.
* **Özet Sonuç:** CV'de en iyi Macro F1 **Random Forest (`max_depth=10, min_samples_leaf=5`)** (`0.3349`, Test Macro F1 `0.3356` — derinlik kısıtı ile overfitting azaltıldı); en yüksek Test Accuracy ve en dengeli genelleme **ANN (`MLPClassifier (128, 64)`)** (`0.3832`).

### Aşama 3 — Görev 2: Regresyon (`03_regresyon.ipynb`) — *Sıradaki Adım*
* **Hedef:** `vote_average` (`vote_count >= 10` → 4.392 film).
* **Modeller (Baseline + en az 2 model):**
  1. **Baseline:** `DummyRegressor(strategy="mean")`
  2. **Model 1:** `Ridge` (doğrusal + L2 regülarizasyon, `alpha` araması)
  3. **Model 2:** `RandomForestRegressor` (ağaç topluluğu, `max_depth` ve `min_samples_leaf` araması)
  4. **Model 3 (Opsiyonel/Güçlü Ek):** `GradientBoostingRegressor` veya `MLPRegressor`
* **Değerlendirme:** Eğitimde 5-katlı `KFold` CV; Eğitim & Test için **MAE, MSE, RMSE, $R^2$ ve MAPE**; **Gerçek–Tahmin (Actual vs. Predicted)** saçılım grafiği (`reg_actual_vs_pred.png`) ve `Model | CV | Eğitim | Test | Yorum` tablosu.

### Aşama 4 — Görev 3: Kümeleme (`04_kumeleme.ipynb`) — *Sıradaki Adım*
* **Özellikler:** `vote_average` ve `genres`/`primary_genre` tamamen çıkarılmış, ölçeklenmiş bağımsız sayısal film özellikleri (`budget`, `revenue`, `runtime`, `popularity`, `release_year`, `num_companies`, `num_keywords` vb.).
* **Yöntem:** `KMeans` (`random_state=42`, `n_init=10`) ile $k \in [2, 10]$ aralığında tarama.
* **Küme Sayısı ($k$) Gerekçelendirmesi:** **Elbow (Inertia)** ve **Silhouette Skoru** grafikleri (`cluster_elbow_silhouette.png`).
* **Yorumlama:** Seçilen $k$ için her kümenin ortalama/medyan film özellikleri (bütçe, hasılat, süre, dönem, popülerlik) üzerinden anlamlı film profilleri çıkarma (ör. *yüksek bütçeli gişe filmleri*, *düşük bütçeli bağımsız/eski yapımlar* vb.) ve 2B PCA görselleştirmesi (`cluster_pca.png`).

---

## 6. Teslimat ve Sözlü Savunma Kontrol Listesi

- [x] Açık (Public) GitHub reposu açıldı: `film-tmdb-ml`
- [x] `01_eda.ipynb` tamamlandı ve grafikleri üretildi
- [x] `02_siniflandirma.ipynb` tamamlandı (Baseline + LR + RF + ANN)
- [x] `03_regresyon.ipynb` oluşturulup çalıştırılacak
- [x] `04_kumeleme.ipynb` oluşturulup çalıştırılacak
- [x] `README.md` tüm final tabloları ve özetlerle güncellenip GitHub'a push edilecek
- [ ] Notebook'ların Google Colab'da hatasız çalıştığı son kez doğrulanacak
- [ ] El yazısı rapor yazılacak (ilk sayfa öğrenci/teslim/veri bilgileri, veri tanıma, 3 görev, sızıntı & deney tasarımı, kendi cümlelerinle sonuç, en sonda GitHub linki; **tüm sayfalar sıralı numaralı**)
- [ ] CamScanner ile taranıp **`OgrenciNo_Ad_Soyad_ML_F26.pdf`** adıyla (Türkçe karakter ve boşluksuz) Teams'e yüklenecek + asıl kâğıtlar elden teslim edilecek
- [ ] 3–5 dakikalık sözlü savunma hazırlığı (özellikle: *neden `0 -> NaN` yaptım, veri sızıntısını nasıl önledim, ANN mimarilerini nasıl kıyasladım, küme sayısını nasıl seçtim*)
