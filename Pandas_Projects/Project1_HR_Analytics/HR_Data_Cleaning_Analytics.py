"""
PROJECT 1: HR ANALYTICS - Data Cleaning and Visualization
Project Title: Data Cleaning and Visualization for HR Dataset

Objective:
Clean and visualize an HR dataset that includes intentional errors and inconsistencies.
The goal is to prepare the data for trustworthy HR analytics and reporting.

Dataset: Data Cleaning for HR Analytics v1.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 70)
print("PROJECT 1: HR ANALYTICS - DATA CLEANING AND VISUALIZATION")
print("=" * 70)

# Load dataset
print("\nLoading dataset...")
df = pd.read_csv('Data Cleaning for HR Analytics v1.csv')
print(f"Dataset loaded: {df.shape[0]} rows and {df.shape[1]} columns")

# Check for duplicates
print(f"\nDuplicate rows found: {df.duplicated().sum()}")

# Step 1: Remove duplicates
print("\n" + "-" * 70)
print("STEP 1: REMOVING DUPLICATES")
print("-" * 70)
df = df.drop_duplicates()
print(f"After removing duplicates: {df.shape[0]} rows")

# Step 2: Handle missing or invalid data
print("\n" + "-" * 70)
print("STEP 2: HANDLING MISSING OR INVALID DATA")
print("-" * 70)

# Fill missing names
df["Name"] = df["Name"].fillna("Unknown")
print("[OK] Name field cleaned")

# Handle email issues
df["Email"] = df["Email"].replace(["unknown", "not_an_email"], np.nan)
df["Email"] = df["Email"].fillna(method="bfill")
print("[OK] Email field cleaned")

# Clean Age field
df["Age"] = pd.to_numeric(df["Age"], errors='coerce')
df["Age"] = df["Age"].apply(lambda x: x if 18 <= x <= 70 else np.nan)
df["Age"] = df["Age"].fillna(df["Age"].median())
print(f"[OK] Age field cleaned. Median age: {df['Age'].median():.1f} years")

# Clean Salary field
df["Salary"] = pd.to_numeric(df["Salary"], errors='coerce')
df["Salary"] = df["Salary"].apply(lambda x: x if x >= 0 else np.nan)
df["Salary"] = df["Salary"].fillna(df["Salary"].mean())
print(f"[OK] Salary field cleaned. Mean salary: ${df['Salary'].mean():,.2f}")

# Clean date field
df["JoinDate"] = pd.to_datetime(df["JoinDate"], errors='coerce')
print("[OK] JoinDate field cleaned")

# Handle Department and Remarks
df["Department"] = df["Department"].fillna("Not Specified")
df["Remarks"] = df["Remarks"].replace("", np.nan).fillna("No Remarks")
print("[OK] Department and Remarks fields cleaned")

# Step 3: Treat Outliers
print("\n" + "-" * 70)
print("STEP 3: TREATING OUTLIERS USING IQR METHOD")
print("-" * 70)
Q1 = df["Salary"].quantile(0.25)
Q3 = df["Salary"].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
print(f"Salary bounds: Lower=${lower_bound:,.2f}, Upper=${upper_bound:,.2f}")

# Clip outliers to bounds
df["Salary"] = np.clip(df["Salary"], lower_bound, upper_bound)
print("[OK] Salary outliers treated successfully")

# Step 4: Visualizations
print("\n" + "-" * 70)
print("STEP 4: CREATING VISUALIZATIONS")
print("-" * 70)

# Visualization 1: Age Distribution
plt.figure(figsize=(10, 5))
sns.histplot(df["Age"], bins=30, kde=True, color='skyblue')
plt.title("Age Distribution of Employees", fontsize=14, fontweight='bold')
plt.xlabel("Age", fontsize=12)
plt.ylabel("Frequency", fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('HR_Age_Distribution.png')
print("[OK] Created: Age Distribution plot")
plt.show()

# Visualization 2: Salary Distribution with Outliers Treated
plt.figure(figsize=(10, 5))
sns.boxplot(y=df["Salary"], color='lightgreen')
plt.title("Salary Distribution with Outliers Treated", fontsize=14, fontweight='bold')
plt.ylabel("Salary ($)", fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('HR_Salary_Boxplot.png')
print("[OK] Created: Salary Boxplot")
plt.show()

# Visualization 3: Employees per Department
plt.figure(figsize=(10, 6))
dept_order = df["Department"].value_counts().index
sns.countplot(y="Department", data=df, order=dept_order, palette='viridis')
plt.title("Employee Count per Department", fontsize=14, fontweight='bold')
plt.xlabel("Count", fontsize=12)
plt.ylabel("Department", fontsize=12)
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('HR_Department_Count.png')
print("[OK] Created: Department Distribution plot")
plt.show()

# Visualization 4: Employee Joining Trend by Year
df["JoinYear"] = df["JoinDate"].dt.year
plt.figure(figsize=(12, 6))
year_data = df.sort_values("JoinYear")
sns.countplot(x="JoinYear", data=year_data, palette='coolwarm')
plt.title("Employee Joining Trend by Year", fontsize=14, fontweight='bold')
plt.xlabel("Year", fontsize=12)
plt.ylabel("Number of Employees", fontsize=12)
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('HR_Joining_Trend.png')
print("[OK] Created: Joining Trend plot")
plt.show()

# Summary Statistics
print("\n" + "=" * 70)
print("PROJECT SUMMARY")
print("=" * 70)
print(f"\nTotal Records (after cleaning): {len(df)}")
print(f"Total Columns: {len(df.columns)}")
print(f"\nAge Statistics:")
print(f"  Mean: {df['Age'].mean():.1f} years")
print(f"  Median: {df['Age'].median():.1f} years")
print(f"  Range: {df['Age'].min():.1f} - {df['Age'].max():.1f} years")
print(f"\nSalary Statistics:")
print(f"  Mean: ${df['Salary'].mean():,.2f}")
print(f"  Median: ${df['Salary'].median():,.2f}")
print(f"  Range: ${df['Salary'].min():,.2f} - ${df['Salary'].max():,.2f}")
print(f"\nTop 3 Departments:")
print(df['Department'].value_counts().head(3))



