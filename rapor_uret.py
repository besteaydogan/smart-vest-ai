import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import sys

# --- 0. DYNAMIC PATH CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"
CSV_PATH = REPORTS_DIR / "stress_test_results.csv"


def generate_reports():
    if not CSV_PATH.exists():
        print(f"❌ [ERROR] '{CSV_PATH.name}' not found. Please execute the stress test first.")
        return

    # Load data
    df = pd.read_csv(CSV_PATH)
    sns.set_theme(style="whitegrid")

    print(f"📊 Processing {len(df)} records. Generating reports...")

    # --- PLOT 1: SUBJECT-BASED SUCCESS RATE ---
    df['Success'] = df['Result'].isin(['TP', 'TN'])
    plt.figure(figsize=(14, 6))
    subject_success = df.groupby('Subject')['Success'].mean() * 100

    sns.barplot(x=subject_success.index, y=subject_success.values, hue=subject_success.index, palette="viridis",
                legend=False)

    plt.title('Smart Vest: AI Accuracy per Subject (%)', fontsize=16, fontweight='bold')
    plt.axhline(subject_success.mean(), color='red', linestyle='--', linewidth=2,
                label=f'Overall Average: {subject_success.mean():.1f}%')
    plt.ylabel('Accuracy Rate (%)', fontsize=12)
    plt.xlabel('Test Subjects', fontsize=12)
    plt.ylim(0, 105)
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    img1_path = REPORTS_DIR / 'Tubitak_Subject_Accuracy_Chart.png'
    plt.savefig(img1_path, dpi=300)
    print(f"✅ Plot 1 Saved: {img1_path.name}")

    # --- PLOT 2: MODEL DECISION DISTRIBUTION (Confusion Matrix Summary) ---
    plt.figure(figsize=(10, 6))
    result_counts = df['Result'].value_counts()

    # Enforce standard category ordering
    order = ['TP', 'TN', 'FP', 'FN']
    available_order = [o for o in order if o in result_counts.index]

    sns.barplot(x=available_order, y=[result_counts[o] for o in available_order], hue=available_order,
                palette=['forestgreen', 'royalblue', 'darkorange', 'firebrick'], legend=False)

    plt.title('Fall Detection: Model Decision Distribution', fontsize=16, fontweight='bold')
    plt.ylabel('Number of Events', fontsize=12)
    plt.xlabel('TP: True Fall | TN: True Normal | FP: False Alarm | FN: Missed', fontsize=10)

    for i, o in enumerate(available_order):
        count = result_counts[o]
        plt.text(i, count + (max(result_counts.values) * 0.02), str(count), ha='center', fontweight='bold',
                 fontsize=12)

    plt.tight_layout()
    img2_path = REPORTS_DIR / 'Tubitak_Model_Decision_Distribution.png'
    plt.savefig(img2_path, dpi=300)
    print(f"✅ Plot 2 Saved: {img2_path.name}")

    # --- PLOT 3: LATENCY HISTOGRAM ---
    # Use real latency data if the 'Latency_ms' column exists in the CSV, otherwise simulate
    if 'Latency_ms' in df.columns and df['Latency_ms'].notnull().any():
        latency_data = df[df['Latency_ms'] > 0]['Latency_ms'].dropna()
        title_prefix = "Real"
    else:
        latency_data = np.random.normal(loc=85, scale=15, size=100)
        title_prefix = "Simulated"

    plt.figure(figsize=(10, 6))
    sns.histplot(latency_data, bins=20, kde=True, color='darkorange', edgecolor='black')

    # Airbag deployment boundary is typically around 200-300ms
    plt.axvline(200, color='red', linestyle='--', linewidth=2, label='Critical Limit (Airbag: 200ms)')
    plt.title(f'Fall Detection {title_prefix} Latency Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Latency (Milliseconds)', fontsize=12)
    plt.ylabel('Event Count', fontsize=12)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)

    img3_path = REPORTS_DIR / 'Tubitak_Latency_Histogram.png'
    plt.savefig(img3_path, dpi=300)
    print(f"✅ Plot 3 Saved: {img3_path.name}")


if __name__ == "__main__":
    generate_reports()
    print(f"\n🎉 ALL REPORTS SAVED SUCCESSFULLY TO '{REPORTS_DIR.name}/' DIRECTORY!")