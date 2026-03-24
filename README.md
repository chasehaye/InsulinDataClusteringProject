## Meal Pattern Clustering and Analysis
# Overview

This project analyzes Continuous Glucose Monitoring (CGM) and insulin intake data to identify patterns in meal-related glucose responses. It processes time-series data, extracts meaningful features, and applies clustering algorithms to classify meals based on glucose dynamics.

# Features
Reads and processes CGM and insulin CSV data in reverse chronological order.
Segments data into meal and non-meal intervals.
Extracts key features including peak values, rise/fall slopes, mean, standard deviation, and cumulative changes.
# Performs clustering using:
K-Means
DBSCAN
Evaluates clustering quality with metrics: Sum of Squared Errors (SSE), Entropy, and Purity.
# Input
InsulinData.csv – contains timestamped insulin intake data.
CGMData.csv – contains timestamped glucose measurements.
Output
Result.csv – contains clustering evaluation metrics:
SSE (K-Means)
SSE (DBSCAN)
Entropy (K-Means)
Entropy (DBSCAN)
Purity (K-Means)
Purity (DBSCAN)