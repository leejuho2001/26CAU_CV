"""RHD evaluation 및 SHP B1 평가와 2.5D→3D 복원.

라벨 기반 crop 평가입니다. 모델의 3D 상대 깊이와 카메라 투영으로 정규화
3D를 복원하고, 학습 집합의 평균 뼈 길이만으로 크기를 추정합니다.
정답 크기를 이용하는 참고 지표도 따로 계산합니다. 데이터 원본은 읽기만 합니다.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from models import Latent2_5
from rhd_preprocess import crop_hands
from SHPDataset import SHPDataset, preprocess_shp, SHP_TO_RHD

# 모델 관절 순서: 각 손가락은 fingertip에서 MCP 방향.
EDGES = np.asarray([(base + i, base + i + 1) for base in (1, 5, 9, 13, 17) for i in range(3)]
                   + [(base + 3, 0) for base in (1, 5, 9, 13, 17)], dtype=np.int64)


def reconstruct_normalized_3d(uv, relative_z, projection):
    """2D crop 좌표, 정규화 상대 깊이, crop 투영 행렬에서 정규화 3D 복원.

    palm-index MCP 거리가 1이 되도록 root 깊이를 계산합니다. 21개 관절의
    깊이를 예측 root의 상대값으로 재설정합니다. 해가 없거나 양의 깊이가
    아닌 경우 해당 샘플의 valid=False이며 좌표는 NaN입니다.
    """
    uv = np.asarray(uv, dtype=np.float64)
    relative_z = np.asarray(relative_z, dtype=np.float64)
    projection = np.asarray(projection, dtype=np.float64)
    if uv.ndim != 3 or uv.shape[1:] != (21, 2) or relative_z.shape != uv.shape[:2] or projection.shape != (len(uv), 3, 3):
        raise ValueError("예상 형식: uv=(B,21,2), relative_z=(B,21), projection=(B,3,3)")
    hom = np.concatenate([uv, np.ones((*uv.shape[:2], 1))], axis=-1)
    rays = np.einsum('bij,bkj->bki', np.linalg.inv(projection), hom)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        rays = rays / rays[..., 2:3]
        dz = relative_z - relative_z[:, :1]
        dr = rays[:, 8] - rays[:, 0]
        v = dz[:, 8, None] * rays[:, 8]
        a = np.sum(dr * dr, axis=-1)
        b = 2 * np.sum(dr * v, axis=-1)
        c = np.sum(v * v, axis=-1) - 1.0
        disc = b*b - 4*a*c
        depth = (-b + np.sqrt(np.maximum(disc, 0))) / (2*a)
        depth_all = depth[:, None] + dz
        points = rays * depth_all[..., None]
    valid = (np.isfinite(points).all(axis=(1, 2)) & np.isfinite(disc)
             & (a > 1e-12) & (disc >= 0) & (depth_all > 0).all(axis=1))
    points[~valid] = np.nan
    return points, valid


def recover_scale_from_bones(normalized, mean_bones_mm):
    """학습 데이터 평균 뼈 길이에 대한 최소제곱으로 손 크기(mm)를 추정."""
    lengths = np.linalg.norm(normalized[:, EDGES[:, 0]] - normalized[:, EDGES[:, 1]], axis=-1)
    denominator = np.sum(lengths * lengths, axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        scale = (lengths @ np.asarray(mean_bones_mm, dtype=np.float64)) / denominator
    return np.where(np.isfinite(scale) & (scale > 0), scale, np.nan)


def metrics_from_errors(errors, valid, thresholds):
    """관절별 PCK를 평균하고 정규화 AUC, 평균·중앙값 EPE를 계산.

    실패 예측은 inf로 넣습니다. 유효 정답에 대한 PCK에서는 실패로 반영되며,
    EPE는 유한한 예측만으로 계산하고 그 비율을 별도 반환합니다.
    """
    errors, valid = np.asarray(errors), np.asarray(valid, dtype=bool)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if errors.shape != valid.shape or errors.ndim != 2 or errors.shape[1] != 21:
        raise ValueError("errors와 valid는 같은 (N,21) 배열이어야 합니다.")
    if len(thresholds) < 2 or not np.all(np.diff(thresholds) > 0):
        raise ValueError("thresholds는 증가하는 두 개 이상의 값이어야 합니다.")
    counts = valid.sum(axis=0)
    if (counts == 0).any():
        raise ValueError("일부 관절에 유효한 정답이 없습니다.")
    finite = valid & np.isfinite(errors)
    if not finite.any():
        raise ValueError("유한한 예측 오차가 없습니다.")
    pck = np.asarray([(((errors <= t) & valid).sum(axis=0) / counts).mean() for t in thresholds])
    auc = np.trapezoid(pck, thresholds) / (thresholds[-1] - thresholds[0])
    values = errors[finite]
    return {"mean_epe": float(values.mean()), "median_epe": float(np.median(values)),
            "auc": float(auc), "threshold_min": float(thresholds[0]),
            "threshold_max": float(thresholds[-1]), "threshold_count": len(thresholds),
            "pck_at": {f"{t:g}": float(((errors <= t) & valid).sum(axis=0).dot(1 / counts) / 21)
                       for t in (thresholds[0], thresholds[len(thresholds)//2], thresholds[-1])},
            "finite_joint_fraction": float(finite.sum() / valid.sum()),
            "valid_joints": int(valid.sum()), "joint_counts": counts.tolist()}


def training_bone_prior(config, sample_ids):
    """학습에 실제 사용한 RHD/SHP 프레임의 mm 단위 평균 뼈 길이."""
    sums, counts = np.zeros(20), np.zeros(20, dtype=np.int64)

    def add(xyz):
        nonlocal sums, counts
        lens = np.linalg.norm(xyz[:, EDGES[:, 0]] - xyz[:, EDGES[:, 1]], axis=-1)
        good = np.isfinite(lens) & (lens > 1e-8)
        sums += np.where(good, lens, 0).sum(axis=0)
        counts += good.sum(axis=0)

    rhd_ids = sample_ids.get('rhd_train', [])
    if rhd_ids:
        root = Path(config['rhd_root']) / 'training'
        with (root / 'anno_training.pickle').open('rb') as f:
            annotations = pickle.load(f, encoding='latin1')
        xyz = np.asarray([annotations[int(i)]['xyz'][21:42] for i in rhd_ids], dtype=np.float64) * 1000
        xyz[:, 0] = 0.5 * (xyz[:, 0] + xyz[:, 12])
        add(xyz)
    shp_ids = sample_ids.get('shp_train', [])
    if shp_ids:
        from SHPDataset import load_shp_labels
        root = Path(config['shp_root'])
        camera = config.get('camera', 'BB_left')
        suffix = 'BB' if camera == 'BB_left' else 'SK'
        for seq in sorted({x[0] for x in shp_ids}):
            labels = load_shp_labels(root / 'labels' / f'{seq}_{suffix}.mat')
            indices = [int(frame) for name, frame in shp_ids if name == seq]
            xyz = labels[indices][:, SHP_TO_RHD]
            # 강체 회전과 이동은 뼈 길이를 보존합니다.
            add(xyz)
    if (counts == 0).any():
        raise ValueError('학습 데이터에서 평균 뼈 길이를 계산할 수 없습니다.')
    return sums / counts, {'rhd_training_frames': len(rhd_ids), 'shp_training_frames': len(shp_ids),
                           'bone_counts': counts.tolist()}


class RHDEvaluation(Dataset):
    def __init__(self, root):
        self.root = Path(root) / 'evaluation'
        with (self.root / 'anno_evaluation.pickle').open('rb') as f:
            self.annotations = pickle.load(f, encoding='latin1')
        self.ids = []
        self.no_hand = 0
        for i in sorted(self.annotations):
            with Image.open(self.root / 'mask' / f'{i:05d}.png') as im:
                mask = np.asarray(im)
            if np.any((mask >= 2) & (mask <= 33)):
                self.ids.append(int(i))
            else:
                self.no_hand += 1
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, index):
        i = self.ids[index]
        with Image.open(self.root / 'color' / f'{i:05d}.png') as im:
            rgb = np.asarray(im.convert('RGB'))
        with Image.open(self.root / 'mask' / f'{i:05d}.png') as im:
            mask = np.asarray(im)
        crop, = crop_hands(rgb, mask, anno=self.annotations[i], hand='dominant',
                           occupancy=0.70, canonical_right=True, training_output=False)
        xyz = crop['xyz'].astype(np.float64).copy() * 1000
        xyz[0] = 0.5 * (xyz[0] + xyz[12])
        valid3d = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 1e-8)
        uv = crop['uv_original'].astype(np.float64).copy()
        if valid3d[0]:
            p = crop['K_original'] @ xyz[0]
            uv[0] = p[:2] / p[2]
        else:
            uv[0] = np.nan
        valid2d = np.isfinite(uv).all(axis=1) & (uv[:,0] >= 0) & (uv[:,0] <= rgb.shape[1]-1) & (uv[:,1] >= 0) & (uv[:,1] <= rgb.shape[0]-1)
        image = np.ascontiguousarray(crop['rgb'].transpose(2,0,1), dtype=np.float32) / 255.0
        return {'input':image, 'uv':uv, 'xyz':xyz, 'valid2d':valid2d, 'valid3d':valid3d,
                'K_crop':crop['K_crop'], 'A_inv':crop['A_inv'], 'side':crop['hand']}


class SHPEvaluation(Dataset):
    def __init__(self, root, camera):
        self.dataset = SHPDataset(root, split='test', camera=camera, missing='skip', progress=True)
        self.camera = camera
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, index):
        seq, frame, path = self.dataset.samples[index]
        with Image.open(path) as im:
            rgb = np.asarray(im.convert('RGB'))
        crop = preprocess_shp(rgb, self.dataset.annotations[seq][frame], camera=self.camera)
        xyz, uv = crop['xyz'], crop['meta']['uv_original']
        valid2d = np.isfinite(uv).all(axis=1) & (uv[:,0]>=0) & (uv[:,0]<=rgb.shape[1]-1) & (uv[:,1]>=0) & (uv[:,1]<=rgb.shape[0]-1)
        image = np.ascontiguousarray(crop['rgb'].transpose(2,0,1), dtype=np.float32) / 255.0
        return {'input':image, 'uv':uv, 'xyz':xyz, 'valid2d':valid2d, 'valid3d':crop['valid_xyz'],
                'K_crop':crop['meta']['K_crop'], 'A_inv':crop['meta']['A_inv'], 'side':'left'}


def evaluate(model, dataset, device, bones, batch_size, workers, name):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=device.type == 'cuda')
    all2, all3, all3_oracle, valid2, valid3, valid3_oracle = [], [], [], [], [], []
    failures, total, sides = 0, 0, {'left':0, 'right':0}
    model.eval()
    with torch.inference_mode():
        for step, batch in enumerate(loader, 1):
            uv, z = model(batch['input'].to(device, non_blocking=True))
            uv, z = uv.float().cpu().numpy(), z.float().cpu().numpy()
            K = batch['K_crop'].numpy(); A_inv = batch['A_inv'].numpy()
            gt2, gt3 = batch['uv'].numpy(), batch['xyz'].numpy()
            mask2, mask3 = batch['valid2d'].numpy(), batch['valid3d'].numpy()
            hom = np.concatenate([uv, np.ones((*uv.shape[:2],1))], axis=-1)
            raw = np.einsum('bij,bkj->bki', A_inv, hom)
            with np.errstate(divide='ignore', invalid='ignore'):
                raw_uv = raw[:,:,:2] / raw[:,:,2:3]
            err2 = np.linalg.norm(raw_uv - gt2, axis=-1)
            err2[~np.isfinite(err2)] = np.inf
            normalized, valid_pose = reconstruct_normalized_3d(uv,z,K)
            scales = recover_scale_from_bones(normalized,bones)
            gt_scale = np.linalg.norm(gt3[:,8] - gt3[:,0],axis=1)
            pose_ok = valid_pose & np.isfinite(scales)
            mask3 &= mask3[:,:1]
            with np.errstate(invalid='ignore'):
                relative = normalized - normalized[:,:1]
                target = gt3 - gt3[:,:1]
                err3 = np.linalg.norm(relative * scales[:,None,None] - target,axis=-1)
                erroracle = np.linalg.norm(relative * gt_scale[:,None,None] - target,axis=-1)
            err3[~pose_ok] = np.inf
            err3[~np.isfinite(err3)] = np.inf
            erroracle[~np.isfinite(erroracle)] = np.inf
            all2.append(err2); all3.append(err3); all3_oracle.append(erroracle)
            valid2.append(mask2); valid3.append(mask3); valid3_oracle.append(mask3 & np.isfinite(gt_scale[:,None]) & (gt_scale[:,None]>0))
            failures += int((~pose_ok).sum()); total += len(uv)
            for side in batch['side']: sides[side] += 1
            if step % 25 == 0 or step == len(loader): print(f'{name}: {step}/{len(loader)} batches ({total} images)',flush=True)
    e2,e3,eo=np.concatenate(all2),np.concatenate(all3),np.concatenate(all3_oracle)
    m2,m3,mo=np.concatenate(valid2),np.concatenate(valid3),np.concatenate(valid3_oracle)
    return {'images':total,'side_counts':sides,'invalid_3d_reconstructions':failures,
            '2d_original_px_auc_0_30':metrics_from_errors(e2,m2,np.linspace(0,30,20)),
            '3d_estimated_scale_mm_auc_20_50':metrics_from_errors(e3,m3,np.linspace(20,50,31)),
            '3d_estimated_scale_mm_auc_0_50':metrics_from_errors(e3,m3,np.linspace(0,50,51)),
            '3d_gt_scale_reference_mm_auc_20_50':metrics_from_errors(eo,mo,np.linspace(20,50,31))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--config',required=True, help='학습 시 생성한 sample_ids가 담긴 config.json')
    parser.add_argument('--output',required=True)
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--workers',type=int,default=0)
    args=parser.parse_args()
    if args.batch_size < 1 or args.workers < 0: parser.error('batch-size는 양수, workers는 0 이상이어야 합니다.')
    if Path(args.output).exists(): raise FileExistsError(f'결과 파일이 이미 있습니다: {args.output}')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA를 사용할 수 없습니다.')
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    with open(args.config,encoding='utf8') as f: data=json.load(f)
    config, ids=data['config'], data['sample_ids']
    if config.get('data')!='mixed' or not ids.get('rhd_train') or not ids.get('shp_train'):
        raise ValueError('RHD+SHP 혼합 학습의 config.json이 필요합니다.')
    if any(seq.startswith('B1') for seq,frame in ids['shp_train'] + ids.get('shp_val',[])):
        raise ValueError('SHP B1이 학습 또는 검증에 포함되어 독립 테스트가 아닙니다.')
    print(f"Checkpoint epoch={checkpoint['epoch']}, device={device}",flush=True)
    model=Latent2_5(fastBackbone=config.get('fast',False)).to(device)
    model.load_state_dict(checkpoint['model'],strict=True)
    bones, prior_info=training_bone_prior(config,ids)
    shp_bones, shp_prior_info=training_bone_prior(config,{'shp_train': ids['shp_train']})
    print('RHD 평가 평균 뼈 길이:',prior_info,flush=True)
    print('SHP 평가 평균 뼈 길이:',shp_prior_info,flush=True)
    rhd=RHDEvaluation(config['rhd_root'])
    shp=SHPEvaluation(config['shp_root'],config.get('camera','BB_left'))
    result={'checkpoint':str(Path(args.checkpoint).resolve()),'checkpoint_epoch':int(checkpoint['epoch']),
            'crop_protocol':'ground-truth mask bbox for RHD; ground-truth projected joint bbox for SHP; no augmentation',
            'root_definition':'RHD midpoint(wrist,middle MCP); SHP provided palm',
            'rhd_selection':'one dominant visible hand per image; left flipped to right',
            '3d_protocol':'palm aligned; metric scale fitted to train-set mean bone lengths; invalid reconstruction treated as PCK failure',
            'mean_bone_lengths_mm':bones.tolist(),'prior_info':prior_info,
            'shp_mean_bone_lengths_mm':shp_bones.tolist(),'shp_prior_info':shp_prior_info,
            'rhd_evaluation':evaluate(model,rhd,device,bones,args.batch_size,args.workers,'RHD'),
            'shp_B1':evaluate(model,shp,device,shp_bones,args.batch_size,args.workers,'SHP B1')}
    result['rhd_evaluation']['no_hand_excluded']=rhd.no_hand
    result['shp_B1']['missing_counts']=shp.dataset.missing_counts
    dest=Path(args.output);dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print('결과 저장:',dest,flush=True)
    for key in ['rhd_evaluation','shp_B1']:
        print(key,json.dumps(result[key],ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
