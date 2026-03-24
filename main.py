import csv
import random
import numpy as np
import pandas as pd
from collections import deque, Counter
from datetime import datetime, timedelta
from scipy.signal import find_peaks

meal_intake_data = []
meal_intake_amt = []

meal_timestamps = []

def read_csv_reverse_1(file_path):
    with open(file_path, 'r') as file:
        row_deque = deque()
        next(file)
        for row in file:
            row_data = row.strip().split(',')
            row_deque.appendleft(row_data)



        for row in row_deque:
            current_day = row[1]
            current_time = row[2]
            data = row[24]
            if data != "" and data != "0":
                datetime_str = f"{current_day} {current_time}"
                datetime_obj = datetime.strptime(datetime_str, "%m/%d/%Y %H:%M:%S")
                meal_timestamps.append(datetime_obj)
                meal_intake_data.append(row[24])

meal_matrix = []
non_meal_matrix = []

def read_csv_reverse_2(file_path):
    with open(file_path, 'r') as file:
        row_deque = deque()
        next(file)
        for row in file:
            row_data = row.strip().split(',')
            row_deque.appendleft(row_data)

        prev_datetime = None
        sampling = True
        meal_bool = False
        meal_index = 0


        # non meal variables
        non_meal_row = []

        # meal variables
        meal_row = []
        prev_values = []


        for row in row_deque:
            current_day = row[1]
            current_time = row[2]
            data_value = row[30]
            datetime_str = f"{current_day} {current_time}"
            datetime_current = datetime.strptime(datetime_str, "%m/%d/%Y %H:%M:%S")


            if len(prev_values) >= 6:
                prev_values.pop(0)
            prev_values.append(data_value)


            # loop to see if datetime_current exceeds the timestamp and handle
            if len(meal_timestamps) > meal_index and datetime_current > meal_timestamps[meal_index]:
                meal_bool = True
                meal_index += 1
                prev_datetime = None
                non_meal_row.clear()
                meal_row.clear()



            # if check to handle if the 2hr sampling range is exceeded
            if prev_datetime == None:
                prev_datetime = datetime_current
                sampling = True
            elif datetime_current - prev_datetime >= timedelta(hours=2):
                prev_datetime = None
                sampling = False

            
            # handle data aggregatrion into matrix
            if not meal_bool:
                non_meal_row.append(data_value)
                if len(non_meal_row) == 24 or not sampling:
                    non_meal_matrix.append(non_meal_row.copy())
                    prev_datetime = None
                    non_meal_row.clear()
            else:
                if not meal_row:
                    meal_row.extend(prev_values)
                    meal_row.append(data_value) 
                else:
                    meal_row.append(data_value)
                    if len(meal_row) == 30 or not sampling:
                        meal_matrix.append(meal_row.copy())
                        meal_intake_amt.append(meal_intake_data[meal_index - 1])
                        prev_datetime = None
                        meal_row.clear()
                        meal_bool = False


file_path_1 = "InsulinData.csv"
read_csv_reverse_1(file_path_1)
file_path_2 = "CGMData.csv"
read_csv_reverse_2(file_path_2)
   
threshold = 0

i = 0
while i < len(meal_matrix):
    row = meal_matrix[i]
    if len(row) < 30 or len(row) > 30:
        del meal_matrix[i]
        del meal_intake_amt[i]
        continue

    empty_count = row.count("")
    if empty_count > threshold:
        del meal_matrix[i]
        del meal_intake_amt[i]
        continue

    meal_matrix[i] = [0 if value == "" else value for value in row]

    i += 1


def convert_to_numeric(matrix):
    return [[float(value) for value in row] for row in matrix]

meal_matrix = convert_to_numeric(meal_matrix)

matrix_FL = []
label_vec = []

def extract_30_meal(matrix):

    for row in matrix:
        label_vec.append([1])

    for row in matrix:
        
        mean_value = np.mean(row)
        std_dev = np.std(row)
        max_value = np.max(row)
        min_value = np.min(row)
        if min_value != 0:
            diff = (max_value - min_value) / min_value
        else:
            diff = 0
        peaks, _ = find_peaks(row)
        if peaks.size > 0:
            row_np = np.array(row)
            peak_values = row_np[peaks]
            largest_peak_idx = np.argmax(peak_values)
            peak_time = peaks[largest_peak_idx]
            peak_value = row[peak_time]
            descent_start = peaks[largest_peak_idx + 1] if largest_peak_idx + 1 < len(peaks) else len(row) - 1
            descent_value = row[descent_start]
        else:
            peak_time = None
            peak_value = None
            descent_start = None
            descent_value = None


        if peak_time and peak_time != 0:
            rise_slope = (peak_value - row[0]) / peak_time
        else:
            rise_slope = 0

        if descent_start and descent_start != peak_time:
            fall_slope = (descent_value - peak_value) / (descent_start - peak_time)
        else:
            fall_slope = 0

        diff_data = np.diff(row)
        cumulative_diff = np.cumsum(diff_data)
        matrix_FL.append([diff, peak_time if peak_time is not None else -1, peak_value if peak_value is not None else 0, rise_slope, fall_slope, mean_value, std_dev, max_value, min_value, cumulative_diff[-1]])

extract_30_meal(meal_matrix)

meal_intake_floats = [float(item) for item in meal_intake_data]
intake_max_val = max(meal_intake_floats)
intake_min_val = min(meal_intake_floats)



bin_start = intake_min_val
bin_end = intake_max_val
bin_size = 20
bins = []
bin_count = 0

while bin_start <= bin_end:
    bins.append(bin_start)
    bin_start += bin_size
    bin_count += 1
bin_indices = {b: [] for b in bins}


meal_bin_labels = [] 

for i, amt in enumerate(meal_intake_amt):
    amt = float(amt)
    for bin_index, b in enumerate(bins):
        if b <= amt < b + bin_size:
            meal_bin_labels.append(bin_index)
            break

def k_means_clusering(matrix, k):
    max_iters= 100
    centroids = random.sample(matrix, k)
    cluster_assignments = [None] * len(matrix)
    for iteration in range(max_iters):
        new_assignments = []
        for i, data_point in enumerate(matrix):
            distances = [np.linalg.norm(np.array(data_point) - np.array(centroid)) for centroid in centroids]
            new_assignments.append(np.argmin(distances))
        cluster_assignments = new_assignments
        for cluster in range(k):
            cluster_points = [matrix[i] for i in range(len(matrix)) if cluster_assignments[i] == cluster]
            if cluster_points:
                centroids[cluster] = np.mean(cluster_points, axis=0)
    return cluster_assignments, centroids

cluster_assignments, centroids = k_means_clusering(matrix_FL, bin_count)

def dbscan(matrix, k):
    n = len(matrix)
    visited = [False] * n 
    cluster_assignments = [-1] * n
    cluster_id = 0
    min_samples = 7
    eps = 100
    def calculate_distance(point1, point2):
        return np.linalg.norm(np.array(point1) - np.array(point2))
    def neighbor_query(point_idx):
        neighbors = []
        for i in range(n):
            if calculate_distance(matrix[point_idx], matrix[i]) <= eps:
                neighbors.append(i)
        return neighbors
    def expand_cluster(point_idx, neighbors):
        nonlocal cluster_id
        cluster_assignments[point_idx] = cluster_id
        queue = deque(neighbors)
        while queue:
            current_point = queue.popleft()
            if not visited[current_point]:
                visited[current_point] = True
                current_neighbors = neighbor_query(current_point)
                if len(current_neighbors) >= min_samples:
                    queue.extend(current_neighbors)
            if cluster_assignments[current_point] == -1:
                cluster_assignments[current_point] = cluster_id
    for i in range(n):
        if not visited[i]:
            visited[i] = True
            neighbors = neighbor_query(i)
            if len(neighbors) < min_samples:
                cluster_assignments[i] = -1
            else:
                expand_cluster(i, neighbors)
                cluster_id += 1
    unique_clusters = set(cluster_assignments) - {-1}
    num_clusters = len(unique_clusters)
    if num_clusters > k:
        cluster_map = {cluster: i % k for i, cluster in enumerate(unique_clusters)}
        for i in range(n):
            if cluster_assignments[i] != -1:
                cluster_assignments[i] = cluster_map[cluster_assignments[i]]
    elif num_clusters < k:
        cluster_sizes = {cluster: sum(1 for x in cluster_assignments if x == cluster) for cluster in unique_clusters}
        largest_cluster = max(cluster_sizes, key=cluster_sizes.get)
        points_in_largest = [i for i, x in enumerate(cluster_assignments) if x == largest_cluster]
        for i, idx in enumerate(points_in_largest):
            cluster_assignments[idx] = i % k
    return cluster_assignments

cluster_assignments_dbscan = dbscan(matrix_FL, bin_count)

def calculate_sse_k_means(matrix, cluster_assignments, centroids):
    sse = 0
    for i, data_point in enumerate(matrix):
        cluster = cluster_assignments[i]
        centroid = centroids[cluster]
        sse += np.sum((data_point - centroid) ** 2)
    return sse

def calculate_entropy_k_means(matrix, cluster_assignments, k):
    cluster_counts = [0] * k
    for assignment in cluster_assignments:
        cluster_counts[assignment] += 1
    total_points = len(matrix)
    entropy = 0
    for cluster in range(k):
        p = cluster_counts[cluster] / total_points
        if p > 0:
            entropy += -p * np.log2(p)
    return entropy

def calculate_purity_k_means(meal_bin_labels, cluster_assignments):
    total_meals = len(meal_bin_labels)
    purity_sum = 0
    for cluster in set(cluster_assignments):
        cluster_indices = [i for i, assignment in enumerate(cluster_assignments) if assignment == cluster]
        cluster_true_labels = [meal_bin_labels[i] for i in cluster_indices]
        most_common, count = Counter(cluster_true_labels).most_common(1)[0]
        purity_sum += count
    purity = purity_sum / total_meals
    return purity

sse_k_means = calculate_sse_k_means(matrix_FL, cluster_assignments, centroids)
entropy_k_means = calculate_entropy_k_means(matrix_FL, cluster_assignments, bin_count)
purity_k_means = calculate_purity_k_means(meal_bin_labels, cluster_assignments)

def calculate_sse_dbscan(matrix, cluster_assignments):
    sse = 0
    unique_clusters = set(cluster_assignments) - {-1}
    cluster_centroids = {}
    for cluster in unique_clusters:
        cluster_points = [matrix[i] for i in range(len(matrix)) if cluster_assignments[i] == cluster]
        if cluster_points:
            cluster_centroids[cluster] = np.mean(cluster_points, axis=0)
    for i, data_point in enumerate(matrix):
        cluster = cluster_assignments[i]
        if cluster != -1:
            centroid = cluster_centroids[cluster]
            sse += np.sum((data_point - centroid) ** 2)
    return sse

def calculate_entropy_dbscan(matrix, cluster_assignments):
    cluster_counts = {}
    for assignment in cluster_assignments:
        if assignment != -1:
            cluster_counts[assignment] = cluster_counts.get(assignment, 0) + 1
    total_points = len(matrix)
    entropy = 0
    for count in cluster_counts.values():
        p = count / total_points
        if p > 0:
            entropy += -p * np.log2(p)
    return entropy

def calculate_purity_dbscan(meal_bin_labels, cluster_assignments):
    total_meals = len(meal_bin_labels)
    purity_sum = 0
    unique_clusters = set(cluster_assignments) - {-1}
    for cluster in unique_clusters:
        cluster_indices = [i for i, assignment in enumerate(cluster_assignments) if assignment == cluster]
        cluster_true_labels = [meal_bin_labels[i] for i in cluster_indices]
        most_common, count = Counter(cluster_true_labels).most_common(1)[0]
        purity_sum += count
    purity = purity_sum / total_meals
    return purity

sse_dbscan = calculate_sse_dbscan(matrix_FL, cluster_assignments_dbscan)
entropy_dbscan = calculate_entropy_dbscan(matrix_FL, cluster_assignments_dbscan)
purity_dbscan = calculate_purity_dbscan(meal_bin_labels, cluster_assignments_dbscan)

results = [
    sse_k_means,
    sse_dbscan,
    entropy_k_means,
    entropy_dbscan,
    purity_k_means,
    purity_dbscan
]

df_results = pd.DataFrame([results])
df_results.to_csv('Result.csv', index=False, header=False)