"""
Project: Advanced Student Performance Analyzer using NumPy and Linear Algebra
Objective:
    - Evaluate and rank student performance
    - Apply subject-specific weights
    - Normalize scores
    - Predict performance under different grading schemes
    - Perform matrix algebra operations to simulate scoring policy changes
"""

import numpy as np

print("=" * 80)
print("🧠 ADVANCED STUDENT PERFORMANCE ANALYZER USING NUMPY")
print("=" * 80)

# -------------------------------------------------------------
# SECTION 1: DATASET INITIALIZATION
# -------------------------------------------------------------

scores = np.array([
    [85, 78, 92, 88, 91],   # Student 1
    [76, 83, 80, 75, 77],   # Student 2
    [90, 88, 94, 91, 89],   # Student 3
    [65, 70, 72, 68, 66],   # Student 4
    [80, 79, 85, 87, 82],   # Student 5
    [72, 69, 74, 70, 76]    # Student 6
], dtype=float)

subjects = np.array(["Math", "Physics", "Chemistry", "English", "Computer Science"])
num_students, num_subjects = scores.shape

print("\nSECTION 1: BASIC NUMPY INSPECTION")
print("-" * 80)
print(f"Shape of data matrix: {scores.shape}")
print(f"Data type: {scores.dtype}")
print(f"Dimensions: {scores.ndim}")
print(f"Subjects: {subjects.tolist()}")
print(f"Student 3 scores: {scores[2]}")
print(f"Computer Science scores: {scores[:, 4]}")

# -------------------------------------------------------------
# SECTION 2: STATISTICAL ANALYSIS
# -------------------------------------------------------------

print("\nSECTION 2: STATISTICAL ANALYSIS")
print("-" * 80)

student_avg = np.mean(scores, axis=1)
subject_max = np.max(scores, axis=0)
subject_min = np.min(scores, axis=0)
std_subject = np.std(scores, axis=0)
ranking = np.argsort(-student_avg)

for i, avg in enumerate(np.round(student_avg, 2), 1):
    print(f"  Student {i} → Average Score: {avg}")

print("\nSubject-wise Performance:")
for s, mx, mn, sd in zip(subjects, subject_max, subject_min, std_subject):
    print(f"  {s:18s} | Max: {mx:5.1f} | Min: {mn:5.1f} | Std Dev: {sd:5.2f}")

print(f"\nRanking (Best → Worst): {(ranking + 1).tolist()}")

# -------------------------------------------------------------
# SECTION 3: WEIGHTED SCORES & PERFORMANCE INDEX
# -------------------------------------------------------------

print("\nSECTION 3: WEIGHTED SCORES AND PERFORMANCE INDEX")
print("-" * 80)

weights = np.array([0.3, 0.25, 0.2, 0.15, 0.1])
if not np.isclose(weights.sum(), 1.0):
    weights = weights / weights.sum()

weighted_scores = np.dot(scores, weights)

for i, wscore in enumerate(np.round(weighted_scores, 2), 1):
    print(f"  Student {i}: Weighted Performance Index → {wscore}")

# -------------------------------------------------------------
# SECTION 4: NORMALIZATION (Z-SCORE)
# -------------------------------------------------------------

print("\nSECTION 4: NORMALIZATION (Z-SCORE METHOD)")
print("-" * 80)

mean = np.mean(scores, axis=0)
std = np.std(scores, axis=0)
std_safe = np.where(std == 0, 1.0, std)
normalized_scores = (scores - mean) / std_safe

print("Subject Means:", np.round(mean, 2))
print("Subject Std Dev:", np.round(std, 2))
print("\nNormalized Scores (first two students):\n", np.round(normalized_scores[:2], 3))

# -------------------------------------------------------------
# SECTION 5: ADVANCED LINEAR ALGEBRA OPERATIONS
# -------------------------------------------------------------

print("\nSECTION 5: ADVANCED LINEAR ALGEBRA APPLICATIONS")
print("-" * 80)

# (a) Solving a linear system – finding new weights
A = np.array([
    [85, 78, 92],
    [76, 83, 80],
    [90, 88, 94]
], dtype=float)
B = np.array([255, 239, 270], dtype=float)

try:
    x = np.linalg.solve(A, B)
    print("New Weight Vector (exact solution):", np.round(x, 6))
except np.linalg.LinAlgError:
    x, *_ = np.linalg.lstsq(A, B, rcond=None)
    print("System singular → Least Squares Approximation:", np.round(x, 6))

# (b) Inverse of correlation-like matrix
B_corr = np.array([
    [1, 0.85, 0.78],
    [0.85, 1, 0.82],
    [0.78, 0.82, 1]
], dtype=float)
B_inv = np.linalg.inv(B_corr)
print("\nInverse of correlation matrix:\n", np.round(B_inv, 6))

# (c) Covariance matrix of subject scores
cov_matrix = np.cov(scores.T)
print("\nCovariance Matrix of Subjects:\n", np.round(cov_matrix, 3))

# -------------------------------------------------------------
# FINAL SUMMARY INSIGHTS
# -------------------------------------------------------------

print("\n" + "=" * 80)
print("📊 SUMMARY INSIGHTS")
print("=" * 80)
print(f"Top Student: Student {ranking[0] + 1} with Avg = {student_avg[ranking[0]]:.2f}")
print(f"Lowest Student: Student {ranking[-1] + 1} with Avg = {student_avg[ranking[-1]]:.2f}")
print(f"Best Performing Subject: {subjects[np.argmax(mean)]} (Mean = {mean.max():.2f})")
print(f"Most Variable Subject: {subjects[np.argmax(std)]} (Std Dev = {std.max():.2f})")
print("=" * 80)
print("Analysis completed successfully!")
print("=" * 80)
