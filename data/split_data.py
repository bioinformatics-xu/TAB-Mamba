import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

# Set global random seed
np.random.seed(42)

# Set input file path
input_file_path = r'C:\Users\ASUS\Desktop\zhou\ZJY_TASK_0520 - copy\data\compact_c_data.xlsx'

# Set output file paths
train_file_path = r'C:\Users\ASUS\Desktop\zhou\ZJY_TASK_0520 - copy\data\train_data.xlsx'
test_file_path = r'C:\Users\ASUS\Desktop\zhou\ZJY_TASK_0520 - copy\data\test_data.xlsx'

# Read Excel file
data = pd.read_excel(input_file_path)

# Check if label column exists
if 'SurvivalStatusAtReview' not in data.columns:
    raise ValueError("The column 'SurvivalStatusAtReview' does not exist in the dataset, please check the dataset!")

# Randomly split into training and test sets (80% train, 20% test), ensuring consistent label distribution
train_data, test_data = train_test_split(data, test_size=0.2, random_state=42, stratify=data['SurvivalStatusAtReview'])

# Save training and test sets to new Excel files
train_data.to_excel(train_file_path, index=False)
test_data.to_excel(test_file_path, index=False)

print(f"Training set saved to {train_file_path}")
print(f"Test set saved to {test_file_path}")