"""Optimize slice-level logits and evaluate mean predictions per scan."""

import gc
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from tqdm import tqdm


def train_one_epoch(
    criterion, scaler, model, optimizer, scheduler, dataloader, device, epoch
):
    model.train()

    dataset_size = 0
    running_loss = 0.0

    bar = tqdm(enumerate(dataloader), total=len(dataloader))
    print(f"Epoch:{epoch}")

    for _, data in bar:
        _, _, c, h, w = data["image"].size()

        data_img = data["image"].reshape(-1, c, h, w)
        data_label = data["label"].reshape(-1, 1)

        images = data_img.to(device, dtype=torch.float)
        labels = data_label.to(device, dtype=torch.float)

        batch_size = images.size(0)

        with torch.amp.autocast("cuda", enabled=torch.device(device).type == "cuda"):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

        if scheduler is not None:
            scheduler.step()

        running_loss += loss.item() * batch_size
        dataset_size += batch_size

        epoch_loss = running_loss / dataset_size

        bar.set_postfix(
            Epoch=epoch, Train_Loss=epoch_loss, LR=optimizer.param_groups[0]["lr"]
        )
    gc.collect()

    return epoch_loss


@torch.inference_mode()
def valid_one_epoch(optimizer, criterion, model, dataloader, device, epoch):
    model.eval()

    dataset_size = 0
    running_loss = 0.0

    bar = tqdm(enumerate(dataloader), total=len(dataloader))
    true_y = []
    pred_y = []
    for _, data in bar:
        scans, slices, c, h, w = data["image"].size()

        data_img = data["image"].reshape(-1, c, h, w)
        data_label = data["label"].reshape(-1, 1)

        images = data_img.to(device, dtype=torch.float)
        labels = data_label.to(device, dtype=torch.float)

        batch_size = images.size(0)

        outputs = model(images)
        loss = criterion(outputs, labels)

        # The label repeats across a scan's slices. Average probabilities per scan.
        true_y.append(labels.reshape(scans, slices)[:, 0].cpu().numpy())
        scores = torch.sigmoid(outputs).reshape(scans, slices)
        pred_y.append(torch.nan_to_num(scores).mean(dim=1).cpu().numpy())

        running_loss += loss.item() * batch_size
        dataset_size += batch_size

        epoch_loss = running_loss / dataset_size

        bar.set_postfix(
            Epoch=epoch, Valid_Loss=epoch_loss, LR=optimizer.param_groups[0]["lr"]
        )

    true_y = np.concatenate(true_y)
    pred_y = np.concatenate(pred_y)

    gc.collect()

    acc_f1 = f1_score(true_y, np.round(pred_y), average="macro")
    auc_roc = roc_auc_score(true_y, pred_y)
    print(f"Scan macro-F1 {acc_f1:.4f} | ROC AUC {auc_roc:.4f}")
    return epoch_loss, acc_f1, auc_roc


def run_training(
    train_loader,
    valid_loader,
    criterion,
    scaler,
    model,
    bin_save_path,
    job_name,
    optimizer,
    scheduler,
    device,
    num_epochs,
):

    if torch.cuda.is_available():
        print(f"[INFO] Using GPU: {torch.cuda.get_device_name()}\n")

    start = time.time()
    best_epoch_loss = np.inf
    best_scores = {"auc_roc_ECA": 0.0, "f1_ECA": 0.0}
    history = defaultdict(list)
    for epoch in range(1, num_epochs + 1):
        gc.collect()

        train_epoch_loss = train_one_epoch(
            criterion,
            scaler,
            model,
            optimizer,
            scheduler,
            dataloader=train_loader,
            device=device,
            epoch=epoch,
        )

        val_epoch_loss, acc_f1, auc_roc = valid_one_epoch(
            optimizer, criterion, model, valid_loader, device=device, epoch=epoch
        )

        history["Train Loss"].append(train_epoch_loss)
        history["Valid Loss"].append(val_epoch_loss)
        history["Macro F1"].append(acc_f1)
        history["ROC AUC"].append(auc_roc)
        best_epoch_loss = min(best_epoch_loss, val_epoch_loss)

        for metric, score in (("auc_roc_ECA", auc_roc), ("f1_ECA", acc_f1)):
            if score >= best_scores[metric]:
                best_scores[metric] = score
                path = Path(bin_save_path) / metric / job_name
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), path)
                print(f"Saved {path}")

    end = time.time()
    time_elapsed = end - start
    print(
        f"Training complete in {time_elapsed // 3600:.0f}h {(time_elapsed % 3600) // 60:.0f}m {(time_elapsed % 3600) % 60:.0f}s"
    )
    print(f"Best validation loss {best_epoch_loss:.4f}")
    return model, history
