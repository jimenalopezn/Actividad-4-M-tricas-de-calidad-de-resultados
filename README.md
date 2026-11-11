# PySpark E-Commerce Machine Learning & Evaluation Pipeline

## Overview
End-to-end Big Data pipeline built in **PySpark (Spark MLlib)** for processing 42M+ e-commerce records. The project focuses on handling extreme class imbalance (~98% non-purchases vs. 2% purchases) via stratified sampling and custom cost-sensitive weights, benchmarking supervised (Random Forest) and unsupervised (K-Means) architectures under distributed cluster constraints.

---

## Key Features & Achievements
* **Engineered distributed ETL pipelines** processing 42.4M raw interaction logs via PySpark SQL, constructing unique multi-feature partition keys for balanced data ingestion.
* **Mitigated extreme class imbalance** by building a 725k stratified sample ($M$) and calculating inverse-class penalty weights to penalize minority-class prediction errors.
* **Implemented supervised classification pipelines** using StringIndexer, OneHotEncoder, VectorAssembler, and CrossValidator (3-Fold) for Random Forest hyperparameter tuning.
* **Evaluated cluster geometry metrics** on high-dimensional sparse data using PySpark's ClusteringEvaluator (Silhouette Score) and StandardScaler feature normalizers.

---

## Technical Stack
* **Engine & Distributed Compute:** PySpark v4.0 (Spark Session, Spark MLlib, PySpark SQL)
* **Machine Learning Algorithms:** Random Forest Classifier, K-Means Clustering
* **Data Processing & Feature Engineering:** VectorAssembler, OneHotEncoder, StringIndexer, StandardScaler
* **Evaluation & Diagnostics:** MulticlassClassificationEvaluator, BinaryClassificationEvaluator, ClusteringEvaluator, Confusion Matrix Analysis
* **Environment:** Google Colab / PySpark Distributed Environment

---

## Dataset & Processing Pipeline
1. **Raw Ingestion:** 42,448,764 records from 2019-Oct e-commerce clickstream events.
2. **Feature Construction:** Created dynamic time periods (`night`, `morning`, `afternoon`, `evening`), price quartiles (`low`, `medium`, `high`), and top-20 brand cardinality controls.
3. **Stratified Sampling:** Extracted a 2% proportional sample ($725,958$ records) using custom `partition_key` combinations.
4. **Train/Test Splitting:** 80% Training ($580,515$) / 20% Testing ($145,443$).

---

## Experimental Results & Diagnostics

### Supervised Classification (Random Forest)
* **Weighted Precision:** 0.9703
* **Weighted Recall:** 0.6695
* **F1-Score:** 0.7858
* **Diagnostic Finding:** Despite cost-sensitive class weighting, static categorical features alone (brand, hour, price range) lacked sufficient sequential predictive power to fully resolve minority-class (purchase) drop-offs, indicating the need for sequential gradient boosting (XGBoost/LightGBM).

### Unsupervised Clustering (K-Means)
* **Silhouette Score:** 0.1205
* **Diagnostic Finding:** High-dimensional vector dispersion introduced by OneHotEncoding impacted Euclidean distance calculation—highlighting PCA dimension reduction as a prerequisite for future sparse clustering iterations.
