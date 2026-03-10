# JRE Podcast Analysis Report

*Generated on 2026-03-10 01:39*

This report presents findings from an NLP-driven analysis of 2,651 Joe Rogan Experience
podcast episodes spanning December 2009 to March 2026. The analysis covers topic discovery,
guest profiling, episode clustering, and content-based recommendations.

## 1. Dataset Overview

| Metric | Value |
|--------|-------|
| Total episodes | 2,651 |
| Date range | 2009-12-24 → 2026-03-06 |
| Regular episodes | 2,388 |
| MMA episodes | 175 |
| Fight Companions | 65 |
| Other | 23 |
| Unique guests | 1,180 |
| Avg duration | 157 min |
| Median duration | 162 min |
| Longest episode | 320 min (#1530 - Duncan Trussell) |
| Shortest episode | 1 min (Joe Rogan is coming to Spotify starting 9/1) |

## 2. Temporal Trends

### Episodes per Year

| Year | Count | Avg Duration |
|------|-------|-------------|
| 2009 | 2 | 137 min |
| 2010 | 56 | 116 min |
| 2011 | 100 | 110 min |
| 2012 | 122 | 141 min |
| 2013 | 124 | 147 min |
| 2014 | 155 | 158 min |
| 2015 | 159 | 149 min |
| 2016 | 159 | 166 min |
| 2017 | 177 | 152 min |
| 2018 | 206 | 150 min |
| 2019 | 220 | 144 min |
| 2020 | 201 | 161 min |
| 2021 | 191 | 176 min |
| 2022 | 179 | 179 min |
| 2023 | 185 | 169 min |
| 2024 | 186 | 169 min |
| 2025 | 194 | 165 min |
| 2026 | 35 | 156 min |

![Episodes Per Year](plots/episodes_per_year.png)

![Duration Trends](plots/duration_trends.png)

![Release Cadence](plots/release_cadence.png)

## 3. Guest Analysis

### Top 10 Most Frequent Guests

| Guest | Appearances |
|-------|------------|
| Bryan Callen | 53 |
| Duncan Trussell | 53 |
| Joey Diaz | 52 |
| Brian Redban | 50 |
| Ari Shaffir | 47 |
| Eddie Bravo | 37 |
| Brendan Schaub | 34 |
| Tom Segura | 32 |
| Bert Kreischer | 25 |
| Tony Hinchcliffe | 25 |

![Top Repeat Guests](plots/top_repeat_guests.png)

### Guest Profession Distribution

| Profession | Count |
|------------|-------|
| comedian | 567 |
| author | 425 |
| actor | 400 |
| filmmaker | 182 |
| media | 132 |
| business | 122 |
| musician | 122 |
| combat_sports | 119 |
| scientist | 99 |
| journalist | 79 |


### Multi-Guest Episodes

- Total multi-guest episodes: 269

- Average guests per multi-guest episode: 2.1

## 4. Topic Analysis

BERTopic discovered **79** topics from episode descriptions.

### Top 15 Topics

| Topic ID | Episodes | Representative Words |
|----------|----------|---------------------|
| 0 | 200 | 0_mma_ufc_joe joined_joined |
| 1 | 83 | 1_harris_ceo_engineer_entrepreneur |
| 2 | 82 | 2_ms_pat_van_actress |
| 3 | 80 | 3_champion_fighting_martial_justin |
| 4 | 72 | 4_singersongwriter_album_singer_songwriter |
| 5 | 71 | 5_fight companion_companion_fight_watch fights |
| 6 | 49 | 6_joe sits_sits_joe_kevin |
| 7 | 45 | 7_documentary_jeremy_documentary filmmaker_filmmaker |
| 8 | 43 | 8_kevin_jeff_smith_producer |
| 9 | 39 | 9_greg_burr_comedian hosts_hosts podcast |
| 10 | 39 | 10_shane_matt_secret_mark |
| 11 | 38 | 11_physics_physicist_eric_weinstein |
| 12 | 36 | 12_united states_states_united_candidate |
| 13 | 36 | 13_joey_diaz_joey coco_coco |
| 14 | 34 | 14_ari_shaffir_ari shaffir_punch |

*Outlier episodes (not assigned to any topic): 432*

## 5. Episode Clustering

### HDBSCAN Clustering

- Clusters discovered: **20**
- Noise/outlier episodes: **2082**
- Silhouette score: **0.324**

### KMeans Clustering (k=8)

- Silhouette score: **0.042**

### Cluster Summaries (HDBSCAN)

| Cluster | Size | Avg Duration | Dominant Type | Top Guests |
|---------|------|-------------|---------------|------------|
| -1 | 2082 | 154 min | regular | Bert Kreischer, Eddie Bravo, Tom Segura, Aubrey Ma |
| 0 | 21 | 178 min | regular | Graham Hancock, Michael Shermer, Randall Carlson,  |
| 1 | 22 | 162 min | regular | Mike Baker, Mike Benz |
| 2 | 47 | 182 min | regular | Bret Weinstein, Jordan Peterson, Dr. Rhonda Patric |
| 3 | 17 | 169 min | regular | Tim Dillon, Snowpocalypse with Tim Dillon, Alex Jo |
| 4 | 21 | 185 min | regular | Tom Papa, Tom Green |
| 5 | 28 | 181 min | regular | Dave Smith, Brian Simpson, Big Jay Oakerson, Luis  |
| 6 | 21 | 174 min | regular | Greg Fitzsimmons |
| 7 | 22 | 212 min | regular | Shane Gillis, Ari Shaffir, Mark Normand, Matt McCu |
| 8 | 17 | 165 min | regular | Cameron Hanes, Adam Greentree, Steven Rinella |
| 9 | 15 | 125 min | regular | Brian Redban |
| 10 | 54 | 165 min | regular | Brian Redban, Tony Hinchcliffe, Hans Kim, Young Ja |
| 11 | 31 | 186 min | regular | Duncan Trussell, Christopher Ryan, DJ Douggpound,  |
| 12 | 16 | 126 min | regular | Bryan Callen, Steve Rinella, Peter Duesberg |
| 13 | 25 | 177 min | regular | Joey Diaz, Joey "CoCo" Diaz, Brian Redban, Tom Seg |
| 14 | 15 | 169 min | regular | Tom Segura, Christina Pazsitzky, Christina P |
| 15 | 19 | 138 min | regular | Duncan Trussell, Joey Diaz, Ian Edwards, Graham Ha |
| 16 | 75 | 128 min | regular | Ari Shaffir, Joey Diaz, Eddie Bravo, John Heffron, |
| 17 | 23 | 149 min | mma | Brendan Schaub, Bryan Callen, Royce Gracie, Derric |
| 18 | 53 | 199 min | fight_companion | N/A |
| 19 | 27 | 158 min | regular | Bryan Callen, Brendan Schaub, Fight Companion ? |


![HDBSCAN Clusters](plots/umap_hdbscan.png)

![KMeans Clusters](plots/umap_kmeans.png)

![By Episode Type](plots/umap_episode_type.png)

![By Year](plots/umap_year.png)

## 6. Keyword Analysis

### Top 20 Global Keywords

| Keyword | Episode Count | Total Score |
|---------|--------------|-------------|
| joe sits | 368 | 248.83 |
| joe | 288 | 159.54 |
| stand comedian | 155 | 68.21 |
| joe joined | 124 | 70.36 |
| sits | 99 | 46.73 |
| available spotify | 95 | 29.83 |
| hosts podcast | 73 | 31.54 |
| comedian actor | 70 | 29.03 |
| bryan callen | 64 | 37.76 |
| watch fights | 58 | 30.89 |
| eddie bravo | 52 | 29.55 |
| ari shaffir | 49 | 29.21 |
| brendan schaub | 43 | 22.98 |
| tom segura | 41 | 21.62 |
| brian redban | 41 | 25.01 |
| stand comic | 37 | 11.10 |
| comedian host | 36 | 17.30 |
| duncan trussell | 35 | 20.18 |
| spotify | 33 | 11.42 |
| joey diaz | 32 | 21.53 |

## 7. Recommendation Examples

### Similar to: *#2404 - Elon Musk*

| Episode | Guest | Similarity |
|---------|-------|-----------|
| #2223 - Elon Musk | Elon Musk | 0.957 |
| #2054 - Elon Musk  | Elon Musk | 0.954 |
| #1609 - Elon Musk | Elon Musk | 0.922 |
| #2281 - Elon Musk | Elon Musk | 0.830 |
| #1169 - Elon Musk | Elon Musk | 0.715 |

### Similar to: *#1904 - Neil deGrasse Tyson*

| Episode | Guest | Similarity |
|---------|-------|-----------|
| #1658 - Neil deGrasse Tyson | Neil deGrasse Tyson | 0.865 |
| #1159 - Neil deGrasse Tyson | Neil deGrasse Tyson | 0.679 |
| #919 - Neil deGrasse Tyson | Neil deGrasse Tyson | 0.652 |
| #1347 - Neil deGrasse Tyson | Neil deGrasse Tyson | 0.644 |
| #310 - Neil Degrasse Tyson | Neil Degrasse Tyson | 0.560 |

### Similar to: *#1309 - Naval Ravikant*

| Episode | Guest | Similarity |
|---------|-------|-----------|
| #1169 - Elon Musk | Elon Musk | 0.449 |
| #2206 - Chamath Palihapitiya | Chamath Palihapitiya | 0.448 |
| #929 - Dan Peña | Dan Peña | 0.438 |
| #1402 - Boyan Slat | Boyan Slat | 0.423 |
| #1245 - Andrew Yang | Andrew Yang | 0.417 |

### Similar to: *#1555 - Alex Jones & Tim Dillon*

| Episode | Guest | Similarity |
|---------|-------|-----------|
| #1251 - Tim Dillon | Tim Dillon | 0.686 |
| #1457 - Tim Dillon | Tim Dillon | 0.684 |
| #1525 - Tim Dillon | Tim Dillon | 0.683 |
| #1677 - Tim Dillon | Tim Dillon | 0.671 |
| #1390 - Tim Dillon | Tim Dillon | 0.669 |

### Similar to: *#2341 - Bernie Sanders*

| Episode | Guest | Similarity |
|---------|-------|-----------|
| #1330 - Bernie Sanders | Bernie Sanders | 0.785 |
| #1295 - Tulsi Gabbard | Tulsi Gabbard | 0.485 |
| #228 - Bill Burr | Bill Burr | 0.475 |
| #2222 - John Fetterman | John Fetterman | 0.462 |
| #26 - Bill Burr | Bill Burr | 0.447 |

## 8. Methodology

### Preprocessing
- **Text cleaning**: Stripped ad/sponsor blocks, URLs, and disclaimers from descriptions while preserving biographical content
- **Name parsing**: Extracted episode type (regular/MMA/fight companion), episode numbers, and guest names from titles
- **Profession extraction**: Regex-based extraction from bio patterns with normalization to ~15 categories

### NLP Models
- **Embeddings**: `all-MiniLM-L6-v2` (384-dim, sentence-transformers) — pre-normalized for cosine similarity
- **Topic modeling**: BERTopic with UMAP (15 neighbors, 5 components) → HDBSCAN (min cluster 10) → CountVectorizer
- **Keywords**: KeyBERT with MMR diversity (ngram range 1-2)

### Clustering
- **HDBSCAN**: Density-based clustering (min cluster size 15) — auto-determines cluster count
- **KMeans**: Forced k=8 partition for comparison
- **Visualization**: UMAP projection to 2D with interactive Plotly scatter plots

### Recommendation
- **Cosine similarity** over pre-computed embeddings matrix
- Support for episode-based, text-query, and guest-profile similarity

---
*Analysis performed using Python with sentence-transformers, BERTopic, KeyBERT, HDBSCAN, UMAP, scikit-learn, and Plotly.*