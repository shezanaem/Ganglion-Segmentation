import sys
from save_utils import append_metric, save_latest_summary

model = sys.argv[1]
epoch = int(sys.argv[2])
loss = float(sys.argv[3])
score = float(sys.argv[4])

append_metric(
    {
        "model": model,
        "epoch": epoch,
        "loss": round(loss, 5),
        "metric": round(score, 5),
    },
    csv_name="training_progress.csv",
)

save_latest_summary(
    {
        "model": model,
        "last_epoch": epoch,
        "latest_metric": round(score, 5),
    },
    json_name="latest_training_status.json",
)
print(f"Saved {model} epoch {epoch} to results/")
