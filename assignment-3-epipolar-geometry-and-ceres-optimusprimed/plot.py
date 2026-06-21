import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = "results"
PLOT_DIR = "results/plots"

os.makedirs(PLOT_DIR, exist_ok=True)


def plot_cost_history(df, filename):
    plt.figure(figsize=(8, 5))
    plt.plot(df["Iteration"], df["Cost"], marker="o")
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Cost (log scale)")
    plt.title(f"Cost History: {filename}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/{filename}_cost.png")
    plt.close()


def plot_residuals(df, filename):
    plt.figure(figsize=(8, 5))
    plt.scatter(df["Residual_Index"], df["Residual_Magnitude"], s=8)
    plt.xlabel("Residual Index")
    plt.ylabel("Residual Magnitude")
    plt.title(f"Residuals: {filename}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/{filename}_residuals.png")
    plt.close()


def plot_weights(df, filename):
    plt.figure(figsize=(8, 5))
    plt.scatter(df["Residual_Index"], df["Effective_Weight"], s=8)
    plt.xlabel("Residual Index")
    plt.ylabel("Effective Weight")
    plt.title(f"Robust Weights: {filename}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/{filename}_weights.png")
    plt.close()


def main():
    csv_files = glob.glob(os.path.join(RESULTS_DIR, "*.csv"))
    
    if not csv_files:
        print("No CSV files found in results/")
        return
    
    for filepath in csv_files:
        filename = os.path.splitext(os.path.basename(filepath))[0]
        print("Processing:", filename)

        df = pd.read_csv(filepath)

        headers = set(df.columns)

        # Detect file type
        if {"Iteration", "Cost"} <= headers:
            plot_cost_history(df, filename)

        elif {"Residual_Index", "Residual_Magnitude", "Effective_Weight"} <= headers:
            plot_residuals(df, filename)
            plot_weights(df, filename)

        else:
            print(f"Skipping unknown format: {filename}")


if __name__ == "__main__":
    main()
