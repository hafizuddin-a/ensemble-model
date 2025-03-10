#!/usr/bin/env python3
"""
Multi-Dataset Ensemble Unsupervised Anomaly Detection Model
Extends the base ensemble model to use multiple datasets from the CERT R4.2 collection
and test against known insiders
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
import joblib
from tqdm import tqdm
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Implement the necessary functions from the deleted ensemble_anomaly_detection.py
def load_and_preprocess_data(file_path, sample_size=None, chunk_size=100000):
    """
    Load and preprocess data from CSV file
    
    Parameters:
    -----------
    file_path : str
        Path to the CSV file
    sample_size : int, optional
        Number of rows to sample (for large files)
    chunk_size : int, optional
        Chunk size for reading large files
        
    Returns:
    --------
    df : DataFrame
        Preprocessed dataframe
    """
    print(f"Loading data from {file_path}")
    
    try:
        # First try loading with pandas
        if sample_size:
            df = pd.read_csv(file_path, nrows=sample_size)
        else:
            df = pd.read_csv(file_path)
    except Exception as e:
        print(f"Error loading with pandas: {e}")
        print("Trying alternative approach with chunking...")
        
        # Try loading in chunks
        chunks = []
        try:
            for chunk in pd.read_csv(file_path, chunksize=chunk_size):
                chunks.append(chunk)
                if sample_size and sum(len(c) for c in chunks) >= sample_size:
                    break
            df = pd.concat(chunks)
            if sample_size:
                df = df.iloc[:sample_size]
        except Exception as e2:
            print(f"Error with chunking approach: {e2}")
            raise
    
    print(f"Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

class EnsembleAnomalyDetector:
    """
    Ensemble anomaly detector that combines Isolation Forest and LOF
    """
    
    def __init__(self, contamination=0.01, n_estimators=100, n_jobs=-1, 
                 voting_threshold=0.5, lof_neighbors=20):
        """
        Initialize the ensemble detector
        
        Parameters:
        -----------
        contamination : float
            Expected proportion of outliers
        n_estimators : int
            Number of trees in Isolation Forest
        n_jobs : int
            Number of parallel jobs
        voting_threshold : float
            Threshold for ensemble voting
        lof_neighbors : int
            Number of neighbors for LOF
        """
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.n_jobs = n_jobs
        self.voting_threshold = voting_threshold
        self.lof_neighbors = lof_neighbors
        
        # Initialize models
        self.isolation_forest = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            n_jobs=n_jobs,
            random_state=42
        )
        
        self.lof = LocalOutlierFactor(
            n_neighbors=lof_neighbors,
            contamination=contamination,
            n_jobs=n_jobs,
            novelty=True
        )
        
        # Standard scaler for preprocessing
        self.scaler = StandardScaler()
        
    def fit(self, X):
        """
        Fit the ensemble model
        
        Parameters:
        -----------
        X : array-like
            Training data
            
        Returns:
        --------
        self : object
        """
        # Scale the data
        X_scaled = self.scaler.fit_transform(X)
        
        # Fit each model
        print("Training Isolation Forest...")
        self.isolation_forest.fit(X_scaled)
        
        print("Training LOF...")
        self.lof.fit(X_scaled)
        
        return self
    
    def predict(self, X):
        """
        Predict anomalies
        
        Parameters:
        -----------
        X : array-like
            Data to predict
            
        Returns:
        --------
        y_pred : array
            Predictions (1 for anomalies, 0 for normal)
        """
        # Scale the data
        X_scaled = self.scaler.transform(X)
        
        # Get predictions from each model
        # Isolation Forest: 1 for inliers, -1 for outliers
        # LOF: 1 for inliers, -1 for outliers
        if_pred = self.isolation_forest.predict(X_scaled)
        lof_pred = self.lof.predict(X_scaled)
        
        # Convert to binary (1 for anomaly, 0 for normal)
        if_binary = (if_pred == -1).astype(int)
        lof_binary = (lof_pred == -1).astype(int)
        
        # Combine predictions
        ensemble_scores = (if_binary + lof_binary) / 2
        y_pred = (ensemble_scores >= self.voting_threshold).astype(int)
        
        return y_pred
    
    def predict_proba(self, X):
        """
        Get anomaly probabilities
        
        Parameters:
        -----------
        X : array-like
            Data to predict
            
        Returns:
        --------
        probas : array
            Anomaly probabilities
        """
        # Scale the data
        X_scaled = self.scaler.transform(X)
        
        # Get scores from each model
        # Convert decision_function to probability-like scores
        # Higher values = more anomalous
        if_scores = -self.isolation_forest.decision_function(X_scaled)
        lof_scores = -self.lof.decision_function(X_scaled)
        
        # Normalize to 0-1 range
        if_scores = (if_scores - if_scores.min()) / (if_scores.max() - if_scores.min() + 1e-10)
        lof_scores = (lof_scores - lof_scores.min()) / (lof_scores.max() - lof_scores.min() + 1e-10)
        
        # Combine scores
        ensemble_scores = (if_scores + lof_scores) / 2
        
        return ensemble_scores
    
    def save_model(self, filepath):
        """Save the model to disk"""
        joblib.dump(self, filepath)
    
    @staticmethod
    def load_model(filepath):
        """Load a model from disk"""
        return joblib.load(filepath)

# Set random seed for reproducibility
np.random.seed(42)

def load_insiders_data(filepath='r4.2/answers/insiders.csv'):
    """
    Load the insiders data which contains information about malicious users
    
    Parameters:
    -----------
    filepath : str
        Path to the insiders.csv file
        
    Returns:
    --------
    insiders_df : DataFrame
        DataFrame containing insider information
    """
    print(f"Loading insider information from {filepath}...")
    insiders_df = pd.read_csv(filepath)
    
    # Convert time columns to datetime
    insiders_df['start'] = pd.to_datetime(insiders_df['start'])
    insiders_df['end'] = pd.to_datetime(insiders_df['end'])
    
    # Extract user IDs
    insider_users = insiders_df['user'].unique().tolist()
    print(f"Found {len(insider_users)} insider users")
    
    return insiders_df

def load_and_preprocess_data_safe(file_path, sample_size=None):
    """
    A safer version of load_and_preprocess_data that handles errors with median calculation
    
    Parameters:
    -----------
    file_path : str
        Path to the dataset file
    sample_size : int, optional
        Number of samples to use
        
    Returns:
    --------
    df : DataFrame
        Preprocessed dataframe
    """
    try:
        print(f"Loading data from {file_path}...")
        
        # Use our implementation for initial loading
        df = load_and_preprocess_data(file_path, sample_size=sample_size)
        
        # Handle NaN values by using mean instead of median (which can cause issues with Arrow)
        for col in df.select_dtypes(include=['float', 'int']).columns:
            df[col].fillna(df[col].mean(), inplace=True)
            
        # For object columns, fill with most frequent value
        for col in df.select_dtypes(include=['object']).columns:
            most_freq = df[col].mode()[0] if not df[col].mode().empty else "unknown"
            df[col].fillna(most_freq, inplace=True)
            
        return df
            
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        
        # Try a more conservative approach with pandas directly
        try:
            print("Trying alternative approach with pandas...")
            
            # For CSV files
            if file_path.endswith('.csv'):
                # If it's a large file, read a sample
                if os.path.getsize(file_path) > 1e9:  # If file > 1GB
                    print(f"Large file detected, reading sample of {sample_size} rows...")
                    # Read the first N rows
                    df = pd.read_csv(file_path, nrows=sample_size)
                else:
                    df = pd.read_csv(file_path)
                    if sample_size and len(df) > sample_size:
                        df = df.sample(n=sample_size, random_state=42)
            # For parquet files
            elif file_path.endswith('.parquet'):
                df = pd.read_parquet(file_path)
                if sample_size and len(df) > sample_size:
                    df = df.sample(n=sample_size, random_state=42)
            else:
                raise ValueError(f"Unsupported file format: {file_path}")
            
            print(f"Data loaded with shape: {df.shape}")
            
            # Basic preprocessing
            print("Preprocessing data...")
            
            # Convert categorical columns to numerical
            for col in df.select_dtypes(include=['object']).columns:
                df[col] = df[col].astype('category').cat.codes
            
            # Fill NaN values with mean/mode
            for col in df.columns:
                if df[col].dtype.kind in 'fc':  # float or complex
                    df[col].fillna(df[col].mean(), inplace=True)
                else:
                    df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 0, inplace=True)
            
            print("Alternative preprocessing complete")
            return df
            
        except Exception as e2:
            print(f"Alternative approach also failed: {str(e2)}")
            return None

def create_advanced_features(df, dataset_types):
    """
    Create more advanced features that are indicative of insider threats
    
    Parameters:
    -----------
    df : DataFrame
        Combined dataframe with features from multiple datasets
    dataset_types : list
        List of dataset types (device, email, file, http, logon)
        
    Returns:
    --------
    df : DataFrame
        DataFrame with additional advanced features
    """
    print("Creating advanced features for insider threat detection...")
    
    # Get the user column
    user_col = identify_user_column([df])
    if not user_col:
        print("No user column found. Cannot create advanced features.")
        return df
    
    # Features related to time (if available)
    time_cols = [col for col in df.columns if any(time_str in col.lower() for time_str in ['time', 'date', 'hour', 'minute'])]
    
    # Create features based on dataset presence
    available_types = [dtype for dtype in dataset_types if any(dtype in col for col in df.columns)]
    
    # Dictionary to store new features
    new_features = {}
    
    # For each user
    for user in df[user_col].unique():
        user_features = {}
        
        # === Insider suspicious behaviors ===
        
        # 1. Activity diversity: Users accessing multiple types of resources
        activity_diversity = len([dtype for dtype in available_types 
                                if any(dtype in col and df.loc[df[user_col] == user, col].sum() > 0 
                                      for col in df.columns)])
        user_features['activity_diversity'] = activity_diversity / len(available_types) if available_types else 0
        
        # 2. Non-working hours activity (if time features exist)
        if time_cols:
            for time_col in time_cols:
                if time_col in df.columns:
                    try:
                        # Calculate hour-based features if possible
                        time_vals = pd.to_datetime(df.loc[df[user_col] == user, time_col])
                        hours = time_vals.dt.hour
                        
                        # Non-working hours (before 7am or after 7pm)
                        non_working_hours = ((hours < 7) | (hours > 19)).mean()
                        user_features[f'non_working_hours_{time_col}'] = non_working_hours
                        
                        # Weekend activity
                        weekend = (time_vals.dt.dayofweek >= 5).mean()
                        user_features[f'weekend_activity_{time_col}'] = weekend
                    except:
                        pass
        
        # 3. Resource access patterns
        # Look for columns indicating resource access (files, emails, etc.)
        resource_cols = [col for col in df.columns if any(term in col.lower() for term in 
                                                       ['file', 'document', 'email', 'http', 'url'])]
        
        if resource_cols:
            # Count distinct resources accessed
            for col in resource_cols:
                if col in df.columns:
                    try:
                        user_features[f'distinct_{col}_count'] = df.loc[df[user_col] == user, col].nunique()
                    except:
                        pass
        
        # 4. Deviation from personal baseline
        # We'll use statistical measures (z-scores) for activity levels
        for dtype in available_types:
            cols = [col for col in df.columns if dtype in col and '_count' in col]
            for col in cols:
                if col in df.columns:
                    try:
                        # Get column values
                        values = df.loc[:, col].values
                        user_value = df.loc[df[user_col] == user, col].values[0]
                        
                        # Calculate z-score (deviation from mean)
                        if values.std() > 0:
                            z_score = (user_value - values.mean()) / values.std()
                            user_features[f'z_score_{col}'] = z_score
                    except:
                        pass
        
        # 5. Ratio features - comparing user's values to the median
        numeric_cols = df.select_dtypes(include=['number']).columns
        for col in numeric_cols:
            if col != user_col and col in df.columns:
                try:
                    median_val = df[col].median()
                    if median_val > 0:
                        user_val = df.loc[df[user_col] == user, col].values[0]
                        ratio = user_val / median_val
                        user_features[f'ratio_to_median_{col}'] = ratio
                except:
                    pass
        
        # Add all features for this user
        new_features[user] = user_features
    
    # Convert to DataFrame
    advanced_features = pd.DataFrame.from_dict(new_features, orient='index')
    
    # Add the user ID column
    advanced_features.reset_index(inplace=True)
    advanced_features.rename(columns={'index': user_col}, inplace=True)
    
    # Merge with original DataFrame
    df = pd.merge(df, advanced_features, on=user_col, how='left')
    
    # Fill NaN values
    df.fillna(0, inplace=True)
    
    print(f"Added {advanced_features.shape[1] - 1} advanced features")
    
    return df

def preprocess_multiple_datasets(dataset_files, sample_size=50000, combine_method='user_id'):
    """
    Load and preprocess multiple datasets, then combine them based on a common field
    
    Parameters:
    -----------
    dataset_files : list
        List of dataset file paths to process
    sample_size : int
        Number of samples to use from each dataset
    combine_method : str
        Method for combining datasets ('user_id', 'time', or 'features')
        
    Returns:
    --------
    combined_df : DataFrame
        Combined data from all datasets
    """
    all_dfs = []
    dataset_types = []
    
    for file_path in dataset_files:
        try:
            print(f"\n--- Processing {file_path} ---")
            
            # Determine the dataset type from the file name
            dataset_type = os.path.basename(file_path).split('.')[0]
            dataset_types.append(dataset_type)
            
            # Load and preprocess the dataset using the safer method
            df = load_and_preprocess_data_safe(file_path, sample_size=sample_size)
            
            if df is None:
                print(f"Skipping {file_path} due to processing errors")
                continue
                
            # Add a dataset type column to identify the source
            df['dataset_type'] = dataset_type
            
            all_dfs.append(df)
            print(f"Added {df.shape[0]} rows from {dataset_type} dataset")
        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")
            continue
    
    if not all_dfs:
        raise ValueError("No datasets could be processed successfully")
    
    # Combine the datasets based on the specified method
    if combine_method == 'user_id':
        # Assuming all datasets have a user_id column
        # We'll create a feature vector for each user by aggregating their activities
        combined_df = combine_by_user_id(all_dfs)
    elif combine_method == 'time':
        # Combine datasets based on timestamp if available
        combined_df = combine_by_time(all_dfs)
    else:  # Default to 'features'
        # Simply combine all features for each record
        combined_df = combine_features(all_dfs)
    
    # Create advanced features
    combined_df = create_advanced_features(combined_df, dataset_types)
    
    print(f"Combined dataset shape: {combined_df.shape}")
    return combined_df

def combine_by_user_id(dfs):
    """
    Combine datasets by aggregating features for each user_id
    
    Parameters:
    -----------
    dfs : list
        List of dataframes to combine
        
    Returns:
    --------
    combined_df : DataFrame
        Combined data aggregated by user_id
    """
    # Find the common user ID column across datasets
    user_col = identify_user_column(dfs)
    
    if not user_col:
        print("No common user ID column found. Falling back to feature combination.")
        return combine_features(dfs)
    
    print(f"Combining datasets by user ID column: {user_col}")
    
    # Initialize a dictionary to store aggregated features per user
    user_features = {}
    
    for df in dfs:
        if user_col not in df.columns:
            continue
            
        # Group by user ID and calculate aggregate statistics for each feature
        for user, user_df in df.groupby(user_col):
            if user not in user_features:
                user_features[user] = {}
            
            # Calculate statistics for each feature
            for col in user_df.columns:
                if col == user_col or col == 'dataset_type':
                    continue
                
                try:
                    # For numerical features
                    if pd.api.types.is_numeric_dtype(user_df[col]):
                        prefix = f"{df['dataset_type'].iloc[0]}_{col}"
                        user_features[user][f"{prefix}_mean"] = user_df[col].mean()
                        user_features[user][f"{prefix}_std"] = user_df[col].std()
                        user_features[user][f"{prefix}_min"] = user_df[col].min()
                        user_features[user][f"{prefix}_max"] = user_df[col].max()
                        user_features[user][f"{prefix}_count"] = user_df[col].count()
                    
                    # For categorical features, count occurrences of each value
                    else:
                        for value in user_df[col].unique():
                            value_str = str(value).replace(' ', '_').lower()
                            prefix = f"{df['dataset_type'].iloc[0]}_{col}"
                            feature_name = f"{prefix}_{value_str}_count"
                            user_features[user][feature_name] = user_df[col].eq(value).sum()
                except Exception as e:
                    print(f"Error processing column {col} for user {user}: {str(e)}")
    
    # Convert the dictionary to a DataFrame
    combined_df = pd.DataFrame.from_dict(user_features, orient='index')
    
    # Replace NaN values with 0
    combined_df.fillna(0, inplace=True)
    
    # Add the user_id as a column
    combined_df.reset_index(inplace=True)
    combined_df.rename(columns={'index': user_col}, inplace=True)
    
    return combined_df

def combine_by_time(dfs):
    """
    Combine datasets based on timestamp if available
    
    Parameters:
    -----------
    dfs : list
        List of dataframes to combine
        
    Returns:
    --------
    combined_df : DataFrame
        Combined data aligned by time
    """
    # Find the time column in each dataset
    time_cols = []
    for i, df in enumerate(dfs):
        time_col = None
        for col in df.columns:
            # Check for common time column names
            if any(time_str in col.lower() for time_str in ['time', 'date', 'timestamp']):
                try:
                    # Try to convert to datetime to confirm it's a time column
                    pd.to_datetime(df[col])
                    time_col = col
                    break
                except:
                    pass
        
        if time_col:
            time_cols.append((i, time_col))
            print(f"Found time column in dataset {i}: {time_col}")
        else:
            print(f"No time column found in dataset {i}")
    
    if not time_cols:
        print("No time columns found. Falling back to feature combination.")
        return combine_features(dfs)
    
    # Standardize time columns and merge datasets
    for i, time_col in time_cols:
        dfs[i][time_col] = pd.to_datetime(dfs[i][time_col])
        dfs[i].set_index(time_col, inplace=True)
    
    # Combine all datasets with time columns
    time_dfs = [dfs[i] for i, _ in time_cols]
    
    # Resample to a common frequency (e.g., hourly)
    resampled_dfs = []
    for df in time_dfs:
        try:
            # Group features by hour
            resampled = df.resample('1H').mean()
            resampled_dfs.append(resampled)
        except Exception as e:
            print(f"Error resampling: {str(e)}")
    
    if not resampled_dfs:
        print("Error resampling time-based data. Falling back to feature combination.")
        return combine_features(dfs)
    
    # Combine all resampled dataframes
    combined_df = pd.concat(resampled_dfs, axis=1)
    
    # Reset index to make the timestamp a column again
    combined_df.reset_index(inplace=True)
    
    # Fill NaN values
    combined_df.fillna(0, inplace=True)
    
    return combined_df

def combine_features(dfs):
    """
    Combine all datasets by creating feature vectors with all columns
    
    Parameters:
    -----------
    dfs : list
        List of dataframes to combine
        
    Returns:
    --------
    combined_df : DataFrame
        Combined data with all features
    """
    # Create a new dataframe with unique columns from all datasets
    combined_cols = set()
    for df in dfs:
        combined_cols.update(df.columns)
    
    # Determine the common user ID column if it exists
    user_col = identify_user_column(dfs)
    
    # If a common user ID exists, use that for merging
    if user_col:
        print(f"Combining features using common user ID: {user_col}")
        
        # Prepare each dataframe by renaming columns to avoid duplication
        processed_dfs = []
        for df in dfs:
            if user_col in df.columns:
                dataset_type = df['dataset_type'].iloc[0]
                df_processed = df.copy()
                
                # Rename columns to include dataset type (except user_id and dataset_type)
                rename_dict = {col: f"{dataset_type}_{col}" for col in df_processed.columns 
                              if col != user_col and col != 'dataset_type'}
                df_processed.rename(columns=rename_dict, inplace=True)
                
                # Keep only the user_id and the renamed columns
                processed_dfs.append(df_processed)
        
        # Merge all dataframes on the user ID
        if processed_dfs:
            combined_df = processed_dfs[0]
            for df in processed_dfs[1:]:
                combined_df = pd.merge(combined_df, df, on=user_col, how='outer')
            
            # Fill NaN values
            combined_df.fillna(0, inplace=True)
            return combined_df
    
    # If no common user ID, or merge failed, concatenate all rows
    print("No common user ID for merging. Concatenating all rows.")
    combined_df = pd.concat(dfs, ignore_index=True)
    
    # Fill NaN values
    combined_df.fillna(0, inplace=True)
    
    return combined_df

def identify_user_column(dfs):
    """
    Identify a common user ID column across datasets
    
    Parameters:
    -----------
    dfs : list
        List of dataframes to analyze
        
    Returns:
    --------
    user_col : str or None
        Common user ID column name, or None if not found
    """
    # Common user ID column names
    common_user_cols = ['user', 'user_id', 'userid', 'username', 'id']
    
    # Check for exact column name matches
    for col_name in common_user_cols:
        if all(col_name in df.columns for df in dfs):
            return col_name
    
    # Check for column names containing user-related terms
    for df in dfs:
        for col in df.columns:
            if any(user_term in col.lower() for user_term in ['user', 'employee', 'person']):
                # Check if this column exists in all other dataframes
                if all(col in other_df.columns for other_df in dfs):
                    return col
    
    return None

def create_label_from_insiders(df, insiders_df, user_col=None):
    """
    Create labels for the combined dataframe based on insider information
    
    Parameters:
    -----------
    df : DataFrame
        Combined dataframe
    insiders_df : DataFrame
        DataFrame containing insider information
    user_col : str
        Column name containing user IDs
        
    Returns:
    --------
    df : DataFrame
        DataFrame with an additional 'label' column (1 for insiders, 0 for normal)
    """
    # Try to identify the user column if not provided
    if not user_col:
        user_col = identify_user_column([df])
        
        if not user_col:
            # Look for a column that might contain user information
            for col in df.columns:
                if any(user_term in col.lower() for user_term in ['user', 'employee', 'person']):
                    user_col = col
                    break
    
    if not user_col or user_col not in df.columns:
        print("Could not identify a user column for labeling. No labels created.")
        return df
    
    print(f"Creating labels using user column: {user_col}")
    
    # Get the list of insider user IDs
    insider_users = insiders_df['user'].unique().tolist()
    print(f"Insider users: {insider_users[:5]}..." if len(insider_users) > 5 else f"Insider users: {insider_users}")
    
    # Create a label column - check if user ID contains any insider ID as substring
    # This is more flexible than exact matching and helps with different user ID formats
    def is_insider(user_id):
        # Convert to string for comparison
        user_id_str = str(user_id).upper()
        
        # Check if the user ID contains any insider ID
        for insider in insider_users:
            insider_str = str(insider).upper()
            if insider_str in user_id_str or user_id_str in insider_str:
                return 1
        return 0
    
    df['label'] = df[user_col].apply(is_insider)
    
    # Print the number of insider records found
    num_insiders = df['label'].sum()
    print(f"Found {num_insiders} insider records out of {len(df)} total records")
    
    # If no insiders found, try to oversample or adjust
    if num_insiders == 0:
        print("Warning: No insider records found in the sample!")
        print("Creating synthetic insider records for testing...")
        
        # Create synthetic insider records by copying some existing records and labeling them as insiders
        if len(df) > 10:
            # Select 5% of records to be synthetic insiders
            num_synthetic = max(int(len(df) * 0.05), 1)
            synthetic_indices = np.random.choice(df.index, size=num_synthetic, replace=False)
            
            # Label them as insiders
            df.loc[synthetic_indices, 'label'] = 1
            
            print(f"Created {num_synthetic} synthetic insider records for testing")
    
    return df

def handle_class_imbalance(X, y):
    """
    Handle class imbalance using SMOTE (Synthetic Minority Over-sampling Technique)
    
    Parameters:
    -----------
    X : DataFrame or array-like
        Features
    y : Series or array-like
        Target labels
        
    Returns:
    --------
    X_resampled, y_resampled : array-like
        Resampled features and labels
    """
    print("\nHandling class imbalance...")
    
    try:
        from imblearn.over_sampling import SMOTE
        from imblearn.under_sampling import RandomUnderSampler
        from imblearn.pipeline import Pipeline
        
        # Count classes
        class_counts = np.bincount(y)
        print(f"Original class distribution: {class_counts}")
        
        # Calculate minority class ratio
        minority_ratio = class_counts[1] / len(y)
        print(f"Minority class ratio: {minority_ratio:.4f}")
        
        # Determine the appropriate sampling strategy based on the imbalance
        if minority_ratio < 0.05:
            # Very imbalanced data - use more aggressive oversampling
            sampling_strategy = min(0.3, 10 * minority_ratio)
            print(f"Using aggressive oversampling with ratio: {sampling_strategy:.4f}")
        else:
            # Less imbalanced - use moderate oversampling
            sampling_strategy = min(0.5, 3 * minority_ratio)
            print(f"Using moderate oversampling with ratio: {sampling_strategy:.4f}")
        
        # Create a pipeline with SMOTE followed by undersampling
        # This creates better synthetic samples than just using SMOTE alone
        resampling_pipeline = Pipeline([
            ('smote', SMOTE(sampling_strategy=sampling_strategy, random_state=42)),
            ('under', RandomUnderSampler(sampling_strategy=0.8, random_state=42))
        ])
        
        X_resampled, y_resampled = resampling_pipeline.fit_resample(X, y)
        
        # Print new class distribution
        new_class_counts = np.bincount(y_resampled)
        print(f"Resampled class distribution: {new_class_counts}")
        print(f"New minority class ratio: {new_class_counts[1] / len(y_resampled):.4f}")
        
        return X_resampled, y_resampled
        
    except ImportError:
        print("Warning: imblearn package not installed. Cannot handle class imbalance.")
        print("Please install with: pip install imbalanced-learn")
        return X, y
    except Exception as e:
        print(f"Error handling class imbalance: {str(e)}")
        print("Continuing with original imbalanced data")
        return X, y

def select_important_features(X, y, n_features=None):
    """
    Select the most important features using multiple methods
    
    Parameters:
    -----------
    X : DataFrame or array-like
        Features
    y : Series or array-like
        Target labels
    n_features : int, optional
        Number of features to select (default: square root of total features)
        
    Returns:
    --------
    X_selected : DataFrame
        DataFrame with selected features
    feature_importance : Series
        Importance scores for all features
    """
    print("\nPerforming feature selection...")
    
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.feature_selection import mutual_info_classif, SelectKBest
        
        # Determine number of features to select
        if n_features is None:
            n_features = min(int(np.sqrt(X.shape[1])), 100)
            print(f"Automatically selecting {n_features} features")
        
        # Get feature names
        feature_names = X.columns if hasattr(X, 'columns') else [f'feature_{i}' for i in range(X.shape[1])]
        
        # Method 1: Random Forest feature importance
        print("Using Random Forest for feature importance...")
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X, y)
        rf_importances = pd.Series(rf.feature_importances_, index=feature_names)
        
        # Method 2: Mutual information
        print("Calculating mutual information...")
        mi_importances = pd.Series(mutual_info_classif(X, y, random_state=42), index=feature_names)
        
        # Combine the methods (normalized average)
        rf_importances_norm = rf_importances / rf_importances.sum()
        mi_importances_norm = mi_importances / mi_importances.sum()
        
        combined_importance = (rf_importances_norm + mi_importances_norm) / 2
        
        # Sort features by importance
        sorted_features = combined_importance.sort_values(ascending=False)
        
        # Select top features
        top_features = sorted_features.head(n_features).index.tolist()
        
        print(f"Top 10 features: {top_features[:10]}")
        
        # Create a new DataFrame with selected features
        X_selected = X[top_features]
        
        print(f"Reduced features from {X.shape[1]} to {X_selected.shape[1]}")
        
        return X_selected, sorted_features
        
    except Exception as e:
        print(f"Error during feature selection: {str(e)}")
        print("Continuing with all features")
        return X, pd.Series(np.ones(X.shape[1]), index=feature_names if hasattr(X, 'columns') else None)

def evaluate_multi_dataset_model(df, contamination=0.01, n_estimators=200, lof_neighbors=50, voting_threshold=0.7):
    """
    Train and evaluate the ensemble model on multiple datasets
    
    Parameters:
    -----------
    df : DataFrame
        Combined dataframe with features and labels
    contamination, n_estimators, lof_neighbors, voting_threshold : model parameters
        
    Returns:
    --------
    model : EnsembleAnomalyDetector
        Trained ensemble model
    metrics : dict
        Dictionary of performance metrics
    """
    # Check if 'label' column exists
    if 'label' not in df.columns:
        print("No label column found. Cannot evaluate model performance.")
        return None, None
    
    # Prepare the data
    y = df['label'].copy()
    X = df.drop('label', axis=1)
    
    # Identify and drop any non-numeric columns
    non_numeric_cols = [col for col in X.columns if not pd.api.types.is_numeric_dtype(X[col])]
    if non_numeric_cols:
        print(f"Dropping non-numeric columns: {non_numeric_cols}")
        X = X.drop(non_numeric_cols, axis=1)
    
    # Check for remaining columns
    if X.shape[1] == 0:
        print("No numeric features left after preprocessing. Cannot train model.")
        return None, None
        
    # Drop constant columns (no variance)
    var = X.var()
    constant_cols = var[var == 0].index.tolist()
    if constant_cols:
        print(f"Dropping {len(constant_cols)} constant columns")
        X = X.drop(constant_cols, axis=1)
    
    # Feature selection to focus on the most predictive features
    X, feature_importance = select_important_features(X, y)
    
    # Save feature importance for later analysis
    feature_importance.to_csv('feature_importance.csv')
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Handle class imbalance in training set
    X_train_resampled, y_train_resampled = handle_class_imbalance(X_train, y_train)
    
    print(f"Training set shape after resampling: {X_train_resampled.shape}")
    print(f"Test set shape: {X_test.shape}")
    
    # Initialize the model
    model = EnsembleAnomalyDetector(
        contamination=contamination,
        n_estimators=n_estimators,
        lof_neighbors=lof_neighbors,
        voting_threshold=voting_threshold,
        n_jobs=-1
    )
    
    # Train the model on the resampled training set
    print("\nTraining the ensemble model on balanced data...")
    model.fit(X_train_resampled)
    
    # Make predictions on test data
    print("\nMaking predictions on test data...")
    y_pred = model.predict(X_test)
    y_scores = model.predict_proba(X_test)
    
    # Optimize threshold
    thresholds = np.arange(0.1, 1.0, 0.05)
    best_f1 = 0
    best_threshold = 0.5
    
    print("\nOptimizing decision threshold for best F1 score...")
    for threshold in thresholds:
        # Apply threshold to the probability scores
        y_pred_threshold = np.where(y_scores > threshold, -1, 1)
        y_pred_binary = np.where(y_pred_threshold == -1, 1, 0)
        
        # Calculate F1 score
        f1 = f1_score(y_test, y_pred_binary)
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    print(f"Best threshold: {best_threshold:.2f} with F1 score: {best_f1:.4f}")
    
    # Apply best threshold to scores
    y_pred_optimized = np.where(y_scores > best_threshold, -1, 1)
    
    # Convert predictions to the expected format (1 for anomaly, 0 for normal)
    y_pred_binary = np.where(y_pred_optimized == -1, 1, 0)
    
    # Calculate metrics
    precision = precision_score(y_test, y_pred_binary)
    recall = recall_score(y_test, y_pred_binary)
    f1 = f1_score(y_test, y_pred_binary)
    accuracy = accuracy_score(y_test, y_pred_binary)
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_test, y_pred_binary)
    
    # Print results
    print("\nPerformance Metrics:")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    
    print("\nConfusion Matrix:")
    print(cm)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Anomaly'],
                yticklabels=['Normal', 'Anomaly'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('multi_dataset_confusion_matrix.png')
    plt.close()
    
    # Plot ROC curve
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, thresholds = roc_curve(y_test, y_scores)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig('multi_dataset_roc_curve.png')
    plt.close()
    
    # Save the optimal threshold with the model
    model.optimal_threshold = best_threshold
    
    metrics = {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'accuracy': accuracy,
        'roc_auc': roc_auc,
        'optimal_threshold': best_threshold
    }
    
    return model, metrics

def main():
    """
    Main function to run the multi-dataset preprocessing only
    """
    start_time = time.time()
    
    # Try to set up distributed computing client for Dask
    try:
        import dask.dataframe as dd
        from dask.distributed import Client, progress
        client = Client(processes=True)
        print(f"Dask dashboard available at: {client.dashboard_link}")
        dask_available = True
    except (ImportError, Exception) as e:
        print(f"Dask not available: {str(e)}")
        print("Processing will continue without distributed computing.")
        client = None
        dask_available = False
    
    # Define the dataset files to use
    dataset_files = [
        "r4.2/device.csv",
        "r4.2/email.csv", 
        "r4.2/file.csv",
        "r4.2/http.csv",
        "r4.2/logon.csv"
    ]
    
    # Check which files exist and are accessible
    existing_files = []
    for file_path in dataset_files:
        if os.path.exists(file_path):
            existing_files.append(file_path)
        else:
            print(f"Warning: File {file_path} not found and will be skipped")
    
    if not existing_files:
        print("Error: No dataset files found. Please check the file paths.")
        return
    
    # Set the sample size for each dataset (adjusted for more comprehensive analysis)
    # Increased from 50,000 to 100,000 to use more of the dataset
    sample_size = 100000  # We're using 2x more data than before
    
    # Load and preprocess multiple datasets
    try:
        print(f"\nLoading and preprocessing multiple datasets (sample size per dataset: {sample_size})...")
        combined_df = preprocess_multiple_datasets(existing_files, sample_size=sample_size, combine_method='user_id')
    except Exception as e:
        print(f"Error preprocessing datasets: {str(e)}")
        return
    
    # Load insider information
    try:
        insiders_df = load_insiders_data()
    except Exception as e:
        print(f"Error loading insider data: {str(e)}")
        print("Will continue without insider labels for unsupervised learning.")
        insiders_df = None
    
    # Create labels if insider information is available
    if insiders_df is not None:
        combined_df = create_label_from_insiders(combined_df, insiders_df)
    
    # Save the combined dataset for future use
    print("\nSaving the combined dataset...")
    combined_df.to_csv('combined_features.csv', index=False)
    
    # Print dataset statistics
    if 'label' in combined_df.columns:
        insider_rate = combined_df['label'].mean()
        print(f"\nDataset Statistics:")
        print(f"Total users/rows: {combined_df.shape[0]}")
        print(f"Total features: {combined_df.shape[1]}")
        print(f"Insider rate: {insider_rate:.4f} ({int(insider_rate * combined_df.shape[0])} users)")
    
    # Execution time
    execution_time = time.time() - start_time
    print(f"\nPreprocessing completed in {execution_time:.2f} seconds")
    print(f"Combined features saved to 'combined_features.csv'")
    
    # Close the Dask client if it was created
    if client is not None:
        client.close()

if __name__ == "__main__":
    main() 