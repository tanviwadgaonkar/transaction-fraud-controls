"""Run the SQL control checks on the generated data and write reports/exceptions.csv."""
from control_checks import run_checks
from generate_data import generate

if __name__ == "__main__":
    df = generate()
    exceptions = run_checks(df)
    exceptions.to_csv("reports/exceptions.csv", index=False)
    print(exceptions.groupby("check_name").size().to_string())
    print(f"total exception rows: {len(exceptions)} from {len(df)} transactions")
