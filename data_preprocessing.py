# data preprocessing for machine learning
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load dataset
file_path = r'D:\DESKTOP\CFD_ML\carotid_dataset_new.csv'
df = pd.read_csv(file_path)

# Step 1: Encode 'Sex' column: male -> 1, female -> 0
df['Sex'] = df['Sex'].map({'male': 1, 'female': 0})


# Step 7: Save the processed file
output_path = r'D:\DESKTOP\CFD_ML\carotid_dataset_processed.csv'
df.to_csv(output_path, index=False, encoding='utf-8-sig')

print("✅ Processing complete. File saved to:", output_path)
