# Data Dictionary (`placementdata.csv`)

## Source

- **Dataset:** [Placement Prediction Dataset](https://www.kaggle.com/datasets/ruchikakumbhar/placement-prediction-dataset) on Kaggle (by `ruchikakumbhar`)
- **License:** CC0 (Public Domain)
- **Size:** 10,000 rows, 12 columns (no missing values or duplicate rows)

## Target Variable

- **`PlacementStatus`** (`Placed` / `NotPlaced`): Binary outcome indicating whether the student was placed.
  - `Placed`: 4,197 rows (41.97%)
  - `NotPlaced`: 5,803 rows (58.03%)

## Features

| Column | Type | Range / Values | Description |
| --- | --- | --- | --- |
| `StudentID` | int | 1 - 10,000 | Row identifier; dropped before training |
| `CGPA` | float | 6.5 - 9.1 (mean 7.70) | Cumulative Grade Point Average (10-point scale) |
| `Internships` | int | 0 - 2 (mean 1.05) | Number of internships completed |
| `Projects` | int | 0 - 3 (mean 2.03) | Number of projects completed |
| `Workshops/Certifications` | int | 0 - 3 (mean 1.01) | Workshops attended or certifications earned |
| `AptitudeTestScore` | int | 60 - 90 (mean 79.45) | Aptitude test score (out of 100) |
| `SoftSkillsRating` | float | 3.0 - 4.8 (mean 4.32) | Soft-skills rating (out of 5) |
| `ExtracurricularActivities` | Yes / No | Yes: 5,854, No: 4,146 | Participation in extracurricular activities |
| `PlacementTraining` | Yes / No | Yes: 7,318, No: 2,682 | Attended campus placement training |
| `SSC_Marks` | int | 55 - 90 (mean 69.16) | Class 10 board percentage |
| `HSC_Marks` | int | 57 - 88 (mean 74.50) | Class 12 board percentage |

## Notes

- Because the dataset does not include college, branch, company, or interview round information, predictions rely strictly on academic, skill, and activity counts.
- Internship and project columns only capture counts, not duration or complexity.
- Having zero missing values across 10,000 rows indicates the dataset was pre-cleaned before publication.
