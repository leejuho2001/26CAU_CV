"""선택한 데이터 전략을 이용하는 Latent 2.5D 학습 진입점."""
import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models import Latent2_5
from train_data import TrainData, RHDStrategy, SHPStrategy
from augmentation import AugmentedDataset


def masked_l1(prediction, target, valid):
    if prediction.shape != target.shape:
        raise ValueError(f"예측과 타깃 크기 불일치: {prediction.shape}, {target.shape}")
    error = (prediction - target).abs()
    if error.ndim == 3:
        error = error.sum(dim=-1)
    total = torch.where(valid, error, torch.zeros_like(error)).sum()
    count = valid.sum()
    return total / count.clamp_min(1), total.detach(), count.detach()


def run_epoch(model, loader, device, alpha, optimizer=None, scaler=None, log_every=100):
    training = optimizer is not None
    model.train(training)
    totals = [0.0, 0, 0.0, 0]
    skipped_updates = 0
    for step, batch in enumerate(loader, 1):
        inputs = batch["input"].to(device, non_blocking=True)
        uv = batch["label"]["uv"].to(device, non_blocking=True)
        z = batch["label"]["z"].to(device, non_blocking=True)
        valid_uv = batch["valid"]["uv"].to(device, non_blocking=True)
        valid_z = batch["valid"]["z"].to(device, non_blocking=True)
        if not (valid_uv.any() or valid_z.any()):
            continue
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                pred_uv, pred_z = model(inputs)
            loss_uv, sum_uv, count_uv = masked_l1(pred_uv, uv, valid_uv)
            loss_z, sum_z, count_z = masked_l1(pred_z, z, valid_z)
            loss = loss_uv + alpha * loss_z
            if not torch.isfinite(loss):
                raise FloatingPointError("손실이 NaN 또는 Inf입니다.")
            if training:
                previous_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                skipped_updates += int(scaler.get_scale() < previous_scale)
        totals[0] += sum_uv.item()
        totals[1] += count_uv.item()
        totals[2] += sum_z.item()
        totals[3] += count_z.item()
        if log_every and (step == 1 or step % log_every == 0 or step == len(loader)):
            print(f"{'train' if training else 'val'} {step}/{len(loader)} loss={loss.item():.4f}", flush=True)
    if not totals[1] or not totals[3]:
        raise RuntimeError("유효한 XY 또는 Z 관절이 없습니다.")
    mean_uv, mean_z = totals[0] / totals[1], totals[2] / totals[3]
    return {"loss": mean_uv + alpha * mean_z, "xy": mean_uv, "z": mean_z,
            "count_xy": totals[1], "count_z": totals[3], "skipped_updates": skipped_updates}


def train(args):
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"출력 폴더가 이미 존재합니다: {output}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA를 사용할 수 없습니다. --device cpu를 선택하세요.")
    strategies = {}
    if args.data in ("rhd", "mixed"):
        if not args.rhd_root:
            raise ValueError("RHD 또는 혼합 학습에는 --rhd-root가 필요합니다.")
        strategies["rhd"] = RHDStrategy(args.rhd_root)
    if args.data in ("shp", "mixed"):
        if not args.shp_root:
            raise ValueError("SHP 또는 혼합 학습에는 --shp-root가 필요합니다.")
        strategies["shp"] = SHPStrategy(args.shp_root, camera=args.camera,
                                        cache_dir=args.shp_cache_dir, use_cache=not args.no_shp_cache,
                                        val_fraction=args.shp_val_fraction, split_mode=args.shp_split)
    train_data = TrainData(strategies, seed=args.seed)
    kwargs = {"batch_size": args.batch_size, "num_workers": args.workers,
              "pin_memory": device.type == "cuda"}
    augmented_train = AugmentedDataset(train_data, apply_hue=args.hue,
                                       hue_degrees=args.hue_degrees)
    train_loader = DataLoader(augmented_train, shuffle=True, generator=torch.Generator().manual_seed(args.seed + 1), **kwargs)
    val_loaders = {name: DataLoader(dataset, shuffle=False, **kwargs)
                   for name, dataset in train_data.validation_sets.items()}
    model = Latent2_5(fastBackbone=args.fast).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    init_path = args.init_checkpoint or args.best_checkpoint
    best_path = args.best_checkpoint or args.init_checkpoint
    start_epoch, history, best = 0, [], float("inf")
    if init_path:
        checkpoint = torch.load(init_path, map_location="cpu", weights_only=False)
        best_checkpoint = (checkpoint if Path(init_path).resolve() == Path(best_path).resolve()
                           else torch.load(best_path, map_location="cpu", weights_only=False))
        for key in ("model", "optimizer", "scheduler", "epoch"):
            if key not in checkpoint:
                raise ValueError(f"재개 체크포인트에 {key!r}가 없습니다: {init_path}")
        if "model" not in best_checkpoint or "bestValLoss" not in best_checkpoint:
            raise ValueError(f"최고 체크포인트에 model 또는 bestValLoss가 없습니다: {best_path}")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if device.type == "cuda" and checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"])
        history = list(checkpoint.get("history", []))
        best = float(best_checkpoint["bestValLoss"])
        if not np.isfinite(best):
            raise ValueError("최고 체크포인트의 bestValLoss가 유한하지 않습니다.")
        # 최고 모델 파일이 현재 구조와 호환되는지도 미리 검사한다.
        model.load_state_dict(best_checkpoint["model"], strict=True)
        model.load_state_dict(checkpoint["model"], strict=True)
        print(f"재개: {init_path} (epoch {start_epoch}, lr={optimizer.param_groups[0]['lr']:.6g})")
        print(f"최고 모델: {best_path} (bestValLoss={best:.6f})")
        print("기존 bestValLoss와 현재 검증 점수는 동일한 데이터·평가 기준일 때 비교 가능합니다.")
    output.mkdir(parents=True, exist_ok=False)
    if best_path:
        shutil.copy2(best_path, output / "best.pt")
    config = vars(args).copy()
    (output / "config.json").write_text(json.dumps({"config": config, "sample_ids": train_data.sample_ids}, ensure_ascii=False, indent=2), encoding="utf-8")
    sizes = ", ".join(f"{name}: train={len(split.train)} val={len(split.val)}" for name, split in train_data.splits.items())
    print(sizes, flush=True)
    for epoch in range(start_epoch + 1, start_epoch + args.epochs + 1):
        used_lr = optimizer.param_groups[0]["lr"]
        training = run_epoch(model, train_loader, device, args.alpha, optimizer, scaler, args.log_every)
        val = {name: run_epoch(model, loader, device, args.alpha, log_every=args.log_every)
               for name, loader in val_loaders.items()}
        score = sum(result["loss"] for result in val.values()) / len(val)
        scheduler.step()
        history.append({"epoch": epoch, "lr": used_lr, "train": training, "val": val, "balanced_val_loss": score})
        val_log = " ".join(f"{name}={result['loss']:.4f}" for name, result in val.items())
        print(f"epoch {epoch}/{start_epoch + args.epochs} train={training['loss']:.4f} {val_log} balanced={score:.4f} skipped={training['skipped_updates']}", flush=True)
        improved = score < best
        best = min(best, score)
        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "history": history,
                 "bestValLoss": best, "config": config, "split_file": "config.json"}
        torch.save(state, output / "last.pt")
        if improved:
            torch.save(state, output / "best.pt")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=["rhd", "shp", "mixed"], default="mixed", help="학습에 사용할 데이터셋")
    parser.add_argument("--rhd-root", help="RHD_published_v2 경로")
    parser.add_argument("--shp-root", help="SHP의 images와 labels 상위 경로")
    parser.add_argument("--output", required=True, help="새로 생성할 출력 폴더")
    parser.add_argument("--init-checkpoint", help="재개할 모델, optimizer, scheduler 상태가 담긴 체크포인트")
    parser.add_argument("--best-checkpoint", help="기존 최고 모델과 bestValLoss가 담긴 체크포인트")
    parser.add_argument("--epochs", type=int, default=70, help="이번 실행에서 추가로 학습할 에포크 수")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--camera", choices=["BB_left", "SK_color"], default="BB_left")
    parser.add_argument("--shp-split", choices=["random", "b6"], default="random",
                        help="SHP 분할: random=B2~B6 무작위 프레임, b6=B2~B5 학습/B6 검증")
    parser.add_argument("--shp-val-fraction", type=float, default=0.1,
                        help="random 분할의 SHP 검증 프레임 비율 (기본 0.1; b6에서는 미적용)")
    parser.add_argument("--shp-cache-dir", default="models/cache/shp", help="SHP 전처리 캐시 경로")
    parser.add_argument("--no-shp-cache", action="store_true", help="SHP 캐시를 사용하지 않음")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hue", action="store_true", help="학습 데이터에 색조 증강 적용 (기본 비활성)")
    parser.add_argument("--hue-degrees", type=float, default=10.0,
                        help="색조 변화의 최대 각도: ±도, 0~180 (기본 10; --hue 필요)")
    parser.add_argument("--fast", action="store_true", help="128채널 및 1-3-1 출력층 사용")
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.lr <= 0 or args.alpha < 0:
        parser.error("epochs와 batch-size, lr은 양수여야 하며 workers와 alpha는 음수가 아니어야 합니다.")
    if not 0 < args.shp_val_fraction < 1:
        parser.error("--shp-val-fraction은 0보다 크고 1보다 작아야 합니다.")
    if not np.isfinite(args.hue_degrees) or not 0 <= args.hue_degrees <= 180:
        parser.error("--hue-degrees는 0~180 사이의 유한한 값이어야 합니다.")
    train(args)


if __name__ == "__main__":
    main()
