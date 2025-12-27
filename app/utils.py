import csv
import time
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(LOG_DIR, exist_ok=True)


def log_latency(latency_ms: float):
    file_path = os.path.join(LOG_DIR, "latency_logs.csv")

    write_header = not os.path.exists(file_path)

    with open(file_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["latency_ms"])
        writer.writerow([round(latency_ms, 2)])
