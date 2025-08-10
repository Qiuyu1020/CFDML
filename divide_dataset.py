# divide the dataset to training and validation dataset
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the preprocessed dataset
df = pd.read_csv(r'D:\DESKTOP\CFD_ML\carotid_dataset_processed.csv')

# Split features and target
X = df.drop('StrokeLabel', axis=1)
y = df['StrokeLabel']

# Train-test split (80% train, 20% test), stratify by label to preserve balance
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Combine features and labels back into DataFrames
train_df = pd.concat([X_train, y_train], axis=1)
test_df = pd.concat([X_test, y_test], axis=1)

# Save to CSV
train_df.to_csv(r'D:\DESKTOP\CFD_ML\carotid_train.csv', index=False)
test_df.to_csv(r'D:\DESKTOP\CFD_ML\carotid_test.csv', index=False)

print("Train/test split done. Files saved as 'carotid_train.csv' and 'carotid_test.csv'")
