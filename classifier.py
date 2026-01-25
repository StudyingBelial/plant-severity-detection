import pandas as pd
import os

def classify_severity(score):
    if score <= 10:
        return 'healthy'
    elif score <= 30:
        return 'mild'
    elif score <= 60:
        return 'moderate'
    else:
        return 'severe'

def main():
    # Define file paths
    healthy_path = os.path.join('csv', 'healthy_leaf_paths.csv')
    blighted_path = os.path.join('csv', 'blighted_severity_scores.csv')
    output_path = os.path.join('csv', 'classified_dataset.csv')

    # Read the CSV files
    print(f"Reading {healthy_path}...")
    df_healthy = pd.read_csv(healthy_path)
    
    print(f"Reading {blighted_path}...")
    df_blighted = pd.read_csv(blighted_path)

    # Combine the dataframes
    print("Combining datasets...")
    df_combined = pd.concat([df_healthy, df_blighted], ignore_index=True)

    # Add the classification column
    print("Classifying severity scores...")
    df_combined['classification'] = df_combined['severity_score'].apply(classify_severity)

    # Save the result
    print(f"Saving combined dataset to {output_path}...")
    df_combined.to_csv(output_path, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
