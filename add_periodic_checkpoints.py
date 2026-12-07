from pathlib import Path

SNIPPET = """        if epoch % 10 == 0:
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(), "history": history}, ckpt_dir / f"{tag}_epoch_{epoch:03d}.pth")"""

TARGETS = [
    ("train_unet.py", '                    "patience_counter": patience_counter}, last_path)\n'),
    ("train_maskrcnn.py", '                    "patience_counter": patience_counter}, last_path)\n'),
    ("train_fasterrcnn.py", '                    "scheduler_state": scheduler.state_dict(), "history": history, "best_score": best_score}, last_path)\n'),
]

for fname, anchor in TARGETS:
    p = Path(fname)
    txt = p.read_text(encoding="utf-8")
    if 'ckpt_dir / f"{tag}_epoch_' in txt:
        print(f"{fname}: periodic checkpoint already added")
        continue
    if anchor not in txt:
        print(f"{fname}: anchor not found, please check manually")
        continue
    p.write_text(txt.replace(anchor, anchor + SNIPPET + "\n", 1), encoding="utf-8")
    print(f"{fname}: updated with every-10-epoch checkpoint saving")

