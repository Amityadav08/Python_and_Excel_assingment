# Pandas Data Cleaning Projects

Two data cleaning projects using Pandas to handle real-world messy datasets.

## Project 1: HR Analytics

**Dataset:** 10,000+ employee records with intentional errors

**What I Did:**

- Removed 197 duplicate records
- Fixed placeholder values (unknown, NaN, invalid emails)
- Validated and corrected age (18-70 range) and salary data
- Applied IQR method to treat salary outliers
- Created 4 visualizations showing key insights

**Results:**

- Final clean dataset: 10,003 records
- Average age: 44 years | Average salary: $75,643
- Top department: HR with 2,034 employees

**Files:** `HR_Data_Cleaning_Analytics.py`, cleaned CSV, 4 PNG visualizations

---

## Project 2: Healthcare Analytics

**Dataset:** 10,000 patient records with inconsistent formatting

**What I Did:**

- Normalized gender values (M/F/Other)
- Validated ages (0-120 range) and corrected dates
- Parsed blood pressure data (split into Systolic/Diastolic)
- Standardized diagnosis names
- Generated 5 visualizations for analysis

**Results:**

- Final clean dataset: 10,000 records
- Average age: 51 years | BP: 134.6/84.8 mmHg
- Top department: Neurology (1,754 visits)

**Files:** `Healthcare_Data_Cleaning_Analytics.py`, cleaned CSV, 5 PNG visualizations

---

## Conclusion

Both projects demonstrate practical data cleaning skills:

- Handling missing and invalid data
- Outlier detection and treatment
- Data normalization and standardization
- Creating meaningful visualizations

All code is tested and working. Output files are saved in respective `outputs/` folders.
