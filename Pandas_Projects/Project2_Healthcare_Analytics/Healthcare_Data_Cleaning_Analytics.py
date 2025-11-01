"""
PROJECT 2: HEALTHCARE DATA ANALYTICS
Project Title: Preparing Patient Records for Clinical Analysis

Problem Statement:
A multi-specialty hospital has compiled patient records from different departments into a central system.
However, the dataset has multiple issues:
- Missing values for key attributes like age, diagnosis, and gender
- Inconsistent formats for dates and medical condition names
- Placeholder or junk entries such as "unknown", "N/A", or "-"
- Unrealistic or outlier values in metrics such as blood pressure or age
- Duplicate records due to system sync errors


Dataset: healthcare_patient_data.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 70)
print("PROJECT 2: HEALTHCARE DATA ANALYTICS - DATA CLEANING AND VISUALIZATION")
print("=" * 70)

# Load Dataset
print("\nLoading dataset...")
df = pd.read_csv('healthcare_patient_data.csv')
print(f"Dataset loaded: {df.shape[0]} rows and {df.shape[1]} columns")

# Check for duplicates
print(f"\nDuplicate rows found: {df.duplicated().sum()}")

# Step 1: Drop duplicate records
print("\n" + "-" * 70)
print("STEP 1: REMOVING DUPLICATE RECORDS")
print("-" * 70)
df = df.drop_duplicates()
print(f"After removing duplicates: {df.shape[0]} rows")

# Step 2: Normalize Gender values
print("\n" + "-" * 70)
print("STEP 2: NORMALIZING GENDER VALUES")
print("-" * 70)
df["Gender"] = df["Gender"].str.strip().str.upper().replace({
    "MALE": "M", "FEMALE": "F", "UNKNOWN": np.nan, "-": np.nan
})
df["Gender"] = df["Gender"].fillna("Other")
print(f"[OK] Gender normalized. Distribution:\n{df['Gender'].value_counts()}")

# Step 3: Fix Age values
print("\n" + "-" * 70)
print("STEP 3: FIXING AGE VALUES")
print("-" * 70)
df["Age"] = pd.to_numeric(df["Age"], errors='coerce')
df["Age"] = df["Age"].apply(lambda x: x if 0 < x < 120 else np.nan)
df["Age"] = df["Age"].fillna(df["Age"].median())
print(f"[OK] Age cleaned. Median age: {df['Age'].median():.1f} years")

# Step 4: Fix VisitDate
print("\n" + "-" * 70)
print("STEP 4: FIXING VISIT DATE")
print("-" * 70)
df["VisitDate"] = pd.to_datetime(df["VisitDate"], errors='coerce')
print("[OK] VisitDate cleaned")

# Step 5: Clean Blood Pressure
print("\n" + "-" * 70)
print("STEP 5: CLEANING BLOOD PRESSURE DATA")
print("-" * 70)
# Convert string like '120/80' to systolic and diastolic
bp_split = df["BloodPressure"].str.extract(r'(?P<Systolic>\d{2,3})/(?P<Diastolic>\d{2,3})')
df["Systolic"] = pd.to_numeric(bp_split["Systolic"], errors='coerce')
df["Diastolic"] = pd.to_numeric(bp_split["Diastolic"], errors='coerce')
# Clip to reasonable ranges
df["Systolic"] = df["Systolic"].clip(90, 200)
df["Diastolic"] = df["Diastolic"].clip(60, 120)
print(f"[OK] Blood Pressure cleaned. Mean: {df['Systolic'].mean():.1f}/{df['Diastolic'].mean():.1f}")

# Step 6: Normalize Diagnoses
print("\n" + "-" * 70)
print("STEP 6: NORMALIZING DIAGNOSES")
print("-" * 70)
df["Diagnosis"] = df["Diagnosis"].str.strip().str.title()
df["Diagnosis"] = df["Diagnosis"].replace({"N/A": np.nan, "-": np.nan})
df["Diagnosis"] = df["Diagnosis"].fillna("Not Specified")
print("[OK] Diagnoses normalized")

# Step 7: Clean Notes
print("\n" + "-" * 70)
print("STEP 7: CLEANING NOTES")
print("-" * 70)
df["Notes"] = df["Notes"].replace(["", "-", "N/A", "unknown"], np.nan)
df["Notes"] = df["Notes"].fillna("No additional notes.")
print("[OK] Notes cleaned")

# Step 8: Visualizations
print("\n" + "-" * 70)
print("STEP 8: CREATING VISUALIZATIONS")
print("-" * 70)

# Visualization 1: Age Distribution
plt.figure(figsize=(10, 5))
sns.histplot(df["Age"], bins=30, kde=True, color='lightcoral')
plt.title("Age Distribution of Patients", fontsize=14, fontweight='bold')
plt.xlabel("Age", fontsize=12)
plt.ylabel("Count", fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('Healthcare_Age_Distribution.png')
print("[OK] Created: Age Distribution plot")
plt.show()

# Visualization 2: Gender Distribution
plt.figure(figsize=(8, 5))
sns.countplot(x="Gender", data=df, palette='pastel')
plt.title("Gender Breakdown", fontsize=14, fontweight='bold')
plt.xlabel("Gender", fontsize=12)
plt.ylabel("Patient Count", fontsize=12)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('Healthcare_Gender_Distribution.png')
print("[OK] Created: Gender Distribution plot")
plt.show()

# Visualization 3: Department Count
plt.figure(figsize=(10, 6))
dept_order = df["Department"].value_counts().index
sns.countplot(y="Department", data=df, order=dept_order, palette='Set2')
plt.title("Patient Visits per Department", fontsize=14, fontweight='bold')
plt.xlabel("Count", fontsize=12)
plt.ylabel("Department", fontsize=12)
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('Healthcare_Department_Count.png')
print("[OK] Created: Department Distribution plot")
plt.show()

# Visualization 4: Blood Pressure - Boxplots
plt.figure(figsize=(8, 5))
sns.boxplot(data=df[["Systolic", "Diastolic"]], palette='muted')
plt.title("Blood Pressure Distribution", fontsize=14, fontweight='bold')
plt.ylabel("Pressure (mm Hg)", fontsize=12)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('Healthcare_BloodPressure_Distribution.png')
print("[OK] Created: Blood Pressure Boxplot")
plt.show()

# Visualization 5: Visit Trend Over Time
plt.figure(figsize=(12, 6))
df["VisitMonth"] = df["VisitDate"].dt.to_period("M")
visit_counts = df.groupby("VisitMonth").size()
plt.plot(visit_counts.index.astype(str), visit_counts.values, marker='o', linewidth=2, markersize=6)
plt.title("Patient Visits Over Time", fontsize=14, fontweight='bold')
plt.xlabel("Visit Month", fontsize=12)
plt.ylabel("Visit Count", fontsize=12)
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('Healthcare_Visit_Trend.png')
print("[OK] Created: Visit Trend plot")
plt.show()

# Summary Statistics
print("\n" + "=" * 70)
print("PROJECT SUMMARY")
print("=" * 70)
print(f"\nTotal Patient Records (after cleaning): {len(df)}")
print(f"Total Columns: {len(df.columns)}")
print(f"\nAge Statistics:")
print(f"  Mean: {df['Age'].mean():.1f} years")
print(f"  Median: {df['Age'].median():.1f} years")
print(f"  Range: {df['Age'].min():.1f} - {df['Age'].max():.1f} years")
print(f"\nBlood Pressure Statistics:")
print(f"  Systolic: Mean={df['Systolic'].mean():.1f}, Median={df['Systolic'].median():.1f}")
print(f"  Diastolic: Mean={df['Diastolic'].mean():.1f}, Median={df['Diastolic'].median():.1f}")
print(f"\nTop 3 Departments:")
print(df['Department'].value_counts().head(3))
print(f"\nTop 3 Diagnoses:")
print(df['Diagnosis'].value_counts().head(3))

print("\n" + "=" * 70)
print("SUCCESS! HEALTHCARE DATA CLEANING PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 70)
