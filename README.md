# 🎵 Musical Clustering — Spotify Audio Features Analysis

> **Master 2 Intelligence Artificielle — Data Mining Project**  
> Unsupervised clustering of 32,828 Spotify tracks using acoustic audio features

---

## 📌 Project Overview

This project applies **unsupervised machine learning** to discover acoustic structure within a large-scale Spotify dataset. Rather than relying on commercial genre labels, we cluster songs based on their **objective audio properties** (energy, danceability, acousticness, etc.) and evaluate how these acoustic clusters correspond to human-defined genres.

**Key finding:** The modest NMI of `0.098` between K-means clusters and real genres is not a methodological failure — it reflects the **multidimensional nature of musical taxonomies**, which integrate cultural, social, and marketing criteria beyond pure acoustic properties.

---

## 📂 Repository Structure

```
Data-MINING/
├── Data/
│   └── spotify_songs.csv          # Spotify dataset (32,833 tracks × 23 features)
├── notebooks/
│   └── Data_mining.ipynb          # Main analysis notebook (4 phases)
├── figures/                       # Generated visualizations (PCA, t-SNE, UMAP, etc.)
├── rapport/
│   └── rapport_data_mining.pdf    # Full academic report (Master 2 IA)
└── README.md
```

---

## 📊 Dataset

| Property | Value |
|---|---|
| Source | [Kaggle — Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/spotify-tracks-dataset) |
| Tracks | 32,828 songs (after cleaning) |
| Features | 23 columns (10 audio features used for clustering) |
| Genres | 6 (EDM, Rap, Pop, R&B, Latin, Rock) |

### Audio Features Used for Clustering

| Feature | Description |
|---|---|
| `danceability` | Suitability for dancing (0–1) |
| `energy` | Perceived intensity and activity (0–1) |
| `loudness` | Average volume in dB |
| `speechiness` | Presence of spoken words (0–1) |
| `acousticness` | Probability of being acoustic (0–1) |
| `instrumentalness` | Absence of vocals (0–1) |
| `liveness` | Presence of live audience (0–1) |
| `valence` | Musical positivity/joy (0–1) |
| `tempo` | Speed in BPM |
| `duration_ms` | Track duration in milliseconds |

---

## 🔬 Methodology — 4 Phases

### Phase 1 · Data Preparation & Exploration
- Loading and initial inspection of 32,833 tracks × 23 columns
- Missing value handling (15 rows removed), no duplicates found
- Descriptive statistics and genre distribution analysis (balanced: 15–18% per genre)
- ANOVA tests showing genres explain only **1–9% of total acoustic variance**

### Phase 2 · Preprocessing & Dimensionality Reduction
- **StandardScaler** normalization on 10 audio features
- **PCA** analysis: PC1 (21.52%) separates energetic vs. calm music; PC2 (15.45%) captures danceability/valence
- 7 components needed to reach 80% explained variance
- **t-SNE** (perplexity=30) and **UMAP** visualizations reveal local micro-structure

### Phase 3 · Comparative Clustering (4 algorithms)
- **K-means** (k=6 and k=2), **DBSCAN** (2 configurations), **GMM** (k=6), **Hierarchical Ward**
- Evaluation on 7 metrics: Silhouette, Davies-Bouldin, Calinski-Harabasz, NMI, ARI, BIC, AIC

### Phase 4 · Cluster Profiling & Semantic Labeling
- Z-score profiling of dominant features per cluster
- Identification of the 3 most discriminating features: `instrumentalness`, `speechiness`, `acousticness`
- Human-interpretable semantic labels assigned to each cluster

---

## 📈 Results

### Algorithm Comparison

| Method | k | Silhouette | NMI | Davies-Bouldin |
|---|---|---|---|---|
| **K-means** | 6 | 0.1369 | **0.0983** | 1.7349 |
| K-means | 2 | 0.1758 | 0.0326 | 2.2285 |
| DBSCAN (MinPts=4) | 2 | 0.5054 | 0.0003 | — |
| DBSCAN (MinPts=15) | 2 | 0.2436 | 0.0001 | — |
| GMM | 6 | -0.0205 | 0.0744 | 4.0008 |
| Hierarchical Ward | 6 | 0.0805 | 0.0832 | 1.9954 |

> ✅ **K-means (k=6)** selected as best method by NMI criterion (genre correspondence)

### Semantic Labels — 6 Acoustic Clusters

| Cluster | Label | Dominant Feature | Main Genres |
|---|---|---|---|
| 0 | 🎉 Energetic-Dance (Latin/Pop) | valence +0.73σ | Latin, Pop |
| 1 | 🎤 Live Performances | liveness +2.74σ | EDM, Rock, Rap |
| 2 | 🎙️ Rap & Vocal Music | speechiness +2.03σ | Rap (53%), R&B |
| 3 | 🎸 Calm Acoustic Ballads | acousticness +1.57σ | R&B, Rock, Pop |
| 4 | 🎹 Instrumental Electronic | instrumentalness +2.95σ | EDM (58%) |
| 5 | ⚡ High-Energy Dance | energy max | EDM, Rock |

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-f7931e?logo=scikit-learn)
![Pandas](https://img.shields.io/badge/pandas-2.x-150458?logo=pandas)

```
pandas · numpy · matplotlib · seaborn · scikit-learn · scipy · umap-learn
```

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/MeDusk/Data-MINING.git
cd Data-MINING

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn scipy umap-learn

# 3. Open the notebook
jupyter notebook notebooks/Data_mining.ipynb
```

> ⚠️ Place the Spotify dataset at `Data/spotify_songs.csv` before running the notebook.

---

## 💡 Key Insights

1. **Genres ≠ Acoustic clusters** — Commercial genres integrate cultural/marketing criteria beyond audio properties. Low NMI (0.098) is expected per MIR literature (0.08–0.15 range).
2. **Binary structure dominates** — The fundamental acoustic opposition is energetic/calm (PC1, 21.52% variance), transcending genre boundaries.
3. **DBSCAN structurally fails** — Musical genres form a continuous acoustic space without density gaps, regardless of parameter tuning.
4. **Top 3 discriminating features**: `instrumentalness` → `speechiness` → `acousticness` (captures: vocals present? if yes, rap or sung? acoustic or electronic?)
5. **GMM advantage**: Captures frontier uncertainty — 0.86% of songs have ambiguous membership (max probability < 0.5), typically pop-rock hybrids.

---

## 📝 Academic Report

The full report (`rapport/rapport_data_mining.pdf`) covers:
- Statistical validation (ANOVA tests)
- Complete PCA loadings analysis
- DBSCAN structural failure explanation
- Soft clustering GMM interpretation
- Implications for music streaming recommendation systems

---

## 🔭 Future Work

- **Deep Learning**: VAE autoencoders for non-linear latent representations
- **Temporal features**: Intro/verse/chorus structure via audio segmentation
- **Multi-modal**: Combine audio + lyrics (TF-IDF, word embeddings)
- **Multi-label**: Model genre overlap (e.g., electro-pop)
- **Human validation**: Perceptual study with music experts as ground truth

---

## 👤 Author

**Mohamed Najid** — Master 2 Intelligence Artificielle, Université Claude Bernard Lyon 1

---

*Project completed as part of the Data Mining course — Master 2 IA*
