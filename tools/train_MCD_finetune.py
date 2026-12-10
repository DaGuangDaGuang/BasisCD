import os
import sys
import heapq
import random

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data.sampler import Sampler
from torch.cuda.amp import autocast, GradScaler
from argparse import ArgumentParser

# 基础库
import dataset_MCD as myDataLoader
import Transforms_MCD as myTransforms
from metric_tool import ConfuseMatrixMeter

from models.model import BasisCD

CANONICAL_DOMAINS = ('LEVIR', 'WHU', 'HT-CD', 'NIR', 'XiongAn')
DOMAIN_TO_ID = {name: idx for idx, name in enumerate(CANONICAL_DOMAINS)}
SELECTION_DOMAINS = ('LEVIR', 'WHU', 'HT-CD', 'NIR')



class HomogeneousBatchSampler(Sampler):
    def __init__(self, dataset_indices, batch_size, weights=None):
        self.dataset_indices = dataset_indices
        self.batch_size = batch_size
        self.num_datasets = len(dataset_indices)
        self.num_batches_per_dataset = [len(d) // batch_size for d in dataset_indices]
        self.total_batches = sum(self.num_batches_per_dataset)
        self.weights = np.array(weights) if weights else np.ones(self.num_datasets)
        self.weights = self.weights / self.weights.sum()

    def __iter__(self):
        shuffled_indices = [np.random.permutation(indices) for indices in self.dataset_indices]
        pointers = [0] * self.num_datasets
        batches_left = self.num_batches_per_dataset.copy()
        generated_batches = 0

        while generated_batches < self.total_batches:
            current_probs = self.weights.copy()
            for i in range(self.num_datasets):
                if batches_left[i] <= 0:
                    current_probs[i] = 0
            if current_probs.sum() == 0:
                break
            current_probs = current_probs / current_probs.sum()

            chosen_ds = np.random.choice(self.num_datasets, p=current_probs)
            start = pointers[chosen_ds]
            end = start + self.batch_size
            yield shuffled_indices[chosen_ds][start:end]

            pointers[chosen_ds] = end
            batches_left[chosen_ds] -= 1
            generated_batches += 1

    def __len__(self):
        return self.total_batches



def BCEDiceLoss(logits, targets):
    if targets.dim() == 3:
        targets = targets.unsqueeze(1)

    if targets.dtype != logits.dtype:
        targets = targets.type_as(logits)

    bce = F.binary_cross_entropy_with_logits(logits, targets)

    smooth = 1.
    input_flat = torch.sigmoid(logits).view(-1)
    target_flat = targets.view(-1)
    intersection = (input_flat * target_flat).sum()
    dice = (2. * intersection + smooth) / (input_flat.sum() + target_flat.sum() + smooth)

    return bce + (1 - dice)


def consistency_loss(t1_feat, t2_feat, target):
    if target.dim() == 3:
        target = target.unsqueeze(1)

    target_small = F.interpolate(target.float(), size=t1_feat.shape[2:], mode='nearest')
    mask_unchanged = (target_small == 0).float()

    with torch.cuda.amp.autocast(enabled=False):
        t1_f = t1_feat.float()
        t2_f = t2_feat.float()
        sim = F.cosine_similarity(t1_f, t2_f, dim=1, eps=1e-6).unsqueeze(1)
        sim = torch.clamp(sim, -1.0, 1.0)
        loss = torch.sum((1.0 - sim) * mask_unchanged) / (torch.sum(mask_unchanged) + 1e-6)

    return loss


def BoundaryAwareLoss(logits, targets):
    """
    边缘感知 Loss。
    """
    if targets.dim() == 3:
        targets = targets.unsqueeze(1)

    gt_float = targets.float()

    dilated = F.max_pool2d(gt_float, kernel_size=3, stride=1, padding=1)
    eroded = -F.max_pool2d(-gt_float, kernel_size=3, stride=1, padding=1)
    edge_mask = dilated - eroded

    pos_weight = 1.0 + 4.0 * edge_mask

    bce = F.binary_cross_entropy_with_logits(
        logits,
        gt_float,
        weight=pos_weight,
        reduction='mean'
    )

    smooth = 1.
    input_flat = torch.sigmoid(logits).view(-1)
    target_flat = gt_float.view(-1)
    intersection = (input_flat * target_flat).sum()
    dice = (2. * intersection + smooth) / (input_flat.sum() + target_flat.sum() + smooth)

    return bce + (1 - dice)


def self_kd_loss(student_logits, teacher_soft_labels):
    """
    Self-Knowledge Distillation Loss.
    """
    student_prob = torch.sigmoid(student_logits)
    loss = F.mse_loss(student_prob, teacher_soft_labels)
    return loss


# --------------------------------------------------------
# Logger
# --------------------------------------------------------
class SimpleLogger:
    def __init__(self, path, resume=False):
        self.path = path
        mode = 'a' if resume else 'w'
        self.file = open(path, mode)

    def log(self, content):
        print(content)
        self.file.write(content + '\n')
        self.file.flush()

    def close(self):
        self.file.close()


def get_model_output(model, pre_img, post_img, dataset_id):

    outputs = model(pre_img, post_img, dataset_id)

    if isinstance(outputs, (list, tuple)):
        if len(outputs) == 5:
            out, t1_c4, t2_c4, aux_list, aux_info = outputs
            return out, t1_c4, t2_c4, aux_list, aux_info
        elif len(outputs) == 3:
            out, t1_c4, t2_c4 = outputs
            return out, t1_c4, t2_c4, None, None

    raise ValueError(f"Unexpected model output format: {type(outputs)}, length={len(outputs)}")



def load_pretrained_weights(model, weight_path, logger=None, strict=True):
    if logger is not None:
        logger.log(f"\n>>> Loading Weights for Fine-tuning: {weight_path}")

    checkpoint = torch.load(weight_path, map_location='cpu')

    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
    else:
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)}")

    new_state_dict = {}
    for k, v in state_dict.items():
        if k.endswith("total_ops") or k.endswith("total_params"):
            continue

        if k.startswith('module.'):
            new_k = k[len('module.'):]
        else:
            new_k = k

        new_state_dict[new_k] = v

    try:
        msg = model.load_state_dict(new_state_dict, strict=strict)
        if logger is not None:
            logger.log(">>> Weights loaded successfully with strict=True.")
        return msg
    except RuntimeError as e:
        if logger is not None:
            logger.log("!!! Strict loading failed.")
            logger.log(str(e))
            logger.log(">>> Trying strict=False. Please check missing/unexpected keys carefully.")

        msg = model.load_state_dict(new_state_dict, strict=False)

        if logger is not None:
            logger.log(f">>> Loaded with strict=False.")
            logger.log(f"Missing keys: {msg.missing_keys[:20]} ... total={len(msg.missing_keys)}")
            logger.log(f"Unexpected keys: {msg.unexpected_keys[:20]} ... total={len(msg.unexpected_keys)}")

        return msg


def train(args, train_loader, model, optimizer, scaler, epoch):
    model.train()
    epoch_loss = 0
    num_batches = len(train_loader)
    avg_loss_meter = 0

    for iter, batched_inputs in enumerate(train_loader):
        img, target, _, dataset_idx_tensor = batched_inputs
        current_dataset_id = dataset_idx_tensor[0].item()

        if args.onGPU:
            pre_img = img[:, 0:3].cuda(non_blocking=True)
            post_img = img[:, 3:6].cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)


        enable_kd = False
        teacher_target = None

        if current_dataset_id in [0, 1, 2, 3, 4]:
            was_training = model.training
            model.eval()

            with torch.no_grad():
                out_orig, _, _, _, _ = get_model_output(
                    model,
                    pre_img,
                    post_img,
                    current_dataset_id
                )
                prob_orig = torch.sigmoid(out_orig)
                pre_flip = torch.flip(pre_img, [3])
                post_flip = torch.flip(post_img, [3])

                out_flip, _, _, _, _ = get_model_output(
                    model,
                    pre_flip,
                    post_flip,
                    current_dataset_id
                )
                prob_flip = torch.flip(torch.sigmoid(out_flip), [3])

                teacher_target = (prob_orig + prob_flip) / 2.0
                teacher_target = teacher_target.detach()
                enable_kd = True

            if was_training:
                model.train()

        optimizer.zero_grad(set_to_none=True)

        with autocast():
            out, t1_c4, t2_c4, aux_list, aux_info = get_model_output(
                model,
                pre_img,
                post_img,
                current_dataset_id
            )

            loss_main = BoundaryAwareLoss(out, target)
            loss_cons = consistency_loss(t1_c4, t2_c4, target)
            loss_deep_sup = 0.0
            aux_weights = [0.5, 0.4, 0.3]

            if aux_list is not None:
                for i, aux_logit in enumerate(aux_list):
                    loss_deep_sup += aux_weights[i] * BCEDiceLoss(aux_logit, target)
            total_loss = loss_main + 0.1 * loss_cons + loss_deep_sup

            if enable_kd:
                loss_kd = self_kd_loss(out, teacher_target)
                total_loss += 0.5 * loss_kd
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"\n[WARNING] NaN detected at Ep:{epoch} It:{iter}. Skipping.")
            optimizer.zero_grad(set_to_none=True)
            continue

        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        epoch_loss += total_loss.item()
        avg_loss_meter = avg_loss_meter * 0.9 + total_loss.item() * 0.1 if iter > 0 else total_loss.item()

        if iter % 50 == 0:
            kd_info = "KD:ON" if enable_kd else "KD:OFF"
            print(
                f'\rEp:[{epoch}] It:[{iter}/{num_batches}] '
                f'D_ID:{current_dataset_id} {kd_info} Loss:{avg_loss_meter:.4f} ',
                end=''
            )

    return epoch_loss / num_batches


@torch.no_grad()
def evaluate(args, loaders, model, logger, mode='Validation'):
    model.eval()
    results = {}

    logger.log(f"\n" + "-" * 20 + f" {mode} " + "-" * 20)
    header = f"{'Dataset':<15} | {'F1':<8} | {'IoU':<8} | {'Pre':<8} | {'Rec':<8}"
    logger.log(header)
    logger.log("-" * len(header))

    for ds_name, info in loaders.items():
        loader = info['loader']
        ds_id = info['id']
        evaluator = ConfuseMatrixMeter(n_class=2)

        for batch in loader:
            img, target = batch[0], batch[1]

            if args.onGPU:
                pre = img[:, 0:3].cuda(non_blocking=True)
                post = img[:, 3:6].cuda(non_blocking=True)
            else:
                pre = img[:, 0:3]
                post = img[:, 3:6]

            out, _, _, _, _ = get_model_output(model, pre, post, ds_id)
            pred = (out > 0).long()

            evaluator.update_cm(
                pr=pred.cpu().numpy(),
                gt=target.numpy()
            )

        scores = evaluator.get_scores()

        f1 = scores.get('F1', 0)
        iou = scores.get('IoU', 0)
        pre = scores.get('precision', scores.get('Pre', 0))
        rec = scores.get('recall', scores.get('Rec', 0))

        results[ds_name] = {
            'F1': f1,
            'IoU': iou,
            'Pre': pre,
            'Rec': rec
        }

        logger.log(f"{ds_name:<15} | {f1:.4f}   | {iou:.4f}   | {pre:.4f}   | {rec:.4f}")

    avg_f1 = np.mean([res['F1'] for res in results.values()])
    logger.log("-" * len(header))
    logger.log(f"Avg F1: {avg_f1:.4f}")

    return results, avg_f1


def main(args):
    if len(args.datasets) != len(args.dataset_roots):
        raise ValueError("--datasets and --dataset_roots must have the same length.")
    if tuple(args.datasets) != CANONICAL_DOMAINS:
        raise ValueError(
            f"Expected canonical domain order {CANONICAL_DOMAINS} to match DSBN/GRP routes, "
            f"got {tuple(args.datasets)}."
        )

    os.makedirs(args.savedir, exist_ok=True)

    latest_ckpt_path = os.path.join(args.savedir, 'latest.pth')
    resume_mode = os.path.exists(latest_ckpt_path)

    logger = SimpleLogger(os.path.join(args.savedir, 'log.txt'), resume=resume_mode)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not resume_mode:
        logger.log(f"Random seed: {args.seed}")

    # Transforms (微调开启强增强)
    mean = [0.485, 0.456, 0.406, 0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225, 0.229, 0.224, 0.225]

    trainDataset_main = myTransforms.Compose([
        myTransforms.Normalize(mean=mean, std=std),
        myTransforms.Scale(args.inWidth, args.inHeight),
        myTransforms.RandomCropResize(int(7. / 224. * args.inWidth)),
        myTransforms.RandomRotate90(),
        myTransforms.RandomFlip(),
        myTransforms.RandomExchange(),
        myTransforms.ToTensor()
    ])

    valDataset = myTransforms.Compose([
        myTransforms.Normalize(mean=mean, std=std),
        myTransforms.Scale(args.inWidth, args.inHeight),
        myTransforms.ToTensor()
    ])

    train_datasets_list = []
    all_indices = []
    global_offset = 0

    if not resume_mode:
        logger.log(f"Loading Datasets...")

    for i, ds_root in enumerate(args.dataset_roots):
        ds = myDataLoader.Dataset("train", file_root=ds_root, transform=trainDataset_main)
        train_datasets_list.append(ds)

        indices = list(range(global_offset, global_offset + len(ds)))
        all_indices.append(indices)
        global_offset += len(ds)

    full_dataset = myDataLoader.MixedDataset(train_datasets_list, sample_weights=None)

    batch_sampler = HomogeneousBatchSampler(
        all_indices,
        args.batch_size,
        weights=args.sample_weights
    )

    trainLoader = torch.utils.data.DataLoader(
        full_dataset,
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,
        pin_memory=True
    )

    val_loaders = {}
    for ds_name, ds_root in zip(args.datasets, args.dataset_roots):
        val_list_path = os.path.join(ds_root, "val", "list", "val.txt")
        if ds_name not in SELECTION_DOMAINS and not os.path.isfile(val_list_path):
            if not resume_mode:
                logger.log(
                    f"  Val dataset {ds_name}: no val split found at {val_list_path}; "
                    "skipped during validation (used in training and final test only)."
                )
            continue
        if ds_name not in SELECTION_DOMAINS and not resume_mode:
            logger.log(
                f"  Val dataset {ds_name}: found optional monitor split at {val_list_path} "
                "(logged for monitoring only; excluded from checkpoint selection)."
            )

        val_data = myDataLoader.Dataset("val", file_root=ds_root, transform=valDataset)

        val_loaders[ds_name] = {
            'loader': torch.utils.data.DataLoader(
                val_data,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=4,
                pin_memory=True
            ),
            'id': DOMAIN_TO_ID[ds_name]
        }

    model = BasisCD(
        num_datasets=len(args.datasets),
        fpn_dim=args.fpn_dim,
        num_proto=args.num_proto,
        proto_temperature=args.proto_temperature
    ).cuda()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.01
    )

    scaler = GradScaler()

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.max_epochs,
        eta_min=1e-6
    )

    start_epoch = 0
    top5_avg_models = []


    if resume_mode:
        logger.log(f"\n>>> Resuming from {latest_ckpt_path}")
        ckpt = torch.load(latest_ckpt_path, map_location='cpu')
        if tuple(ckpt.get('selection_domains', ())) != SELECTION_DOMAINS:
            raise ValueError("This checkpoint does not use four-domain selection. Use a new --savedir.")
        try:
            model.load_state_dict(ckpt['model_state_dict'], strict=True)
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            scaler.load_state_dict(ckpt['scaler_state_dict'])
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])

            start_epoch = ckpt['epoch']
            top5_avg_models = ckpt['top5']

            logger.log(f">>> Resume success. Start from epoch {start_epoch}.")
        except Exception as e:
            logger.log(f"Resume failed: {e}. Restarting fine-tuning from loaded weights.")
            start_epoch = 0

            if args.weights and os.path.exists(args.weights):
                load_pretrained_weights(model, args.weights, logger=logger, strict=True)
            else:
                logger.log(">>> WARNING: No valid weights found after resume failed.")

    elif args.weights and os.path.exists(args.weights):
        load_pretrained_weights(model, args.weights, logger=logger, strict=True)
        start_epoch = 0

    else:
        logger.log(">>> WARNING: No weights loaded. Starting from Scratch!")

    # Train Loop
    for epoch in range(start_epoch, args.max_epochs):
        train_loss = train(args, trainLoader, model, optimizer, scaler, epoch)
        scheduler.step()

        logger.log(f"\nEpoch {epoch} Loss: {train_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

        val_results, _ = evaluate(args, val_loaders, model, logger, mode='Validation')

        avg_f1 = float(np.mean([val_results[ds_name]['F1'] for ds_name in SELECTION_DOMAINS]))
        logger.log(
            f"Checkpoint Avg F1 ({'/'.join(SELECTION_DOMAINS)}, XiongAn excluded): {avg_f1:.4f}"
        )

        curr_path = os.path.join(args.savedir, f"epoch_{epoch}_avg_{avg_f1:.4f}.pth")

        if len(top5_avg_models) < 5:
            torch.save(model.state_dict(), curr_path)
            heapq.heappush(top5_avg_models, (avg_f1, epoch, curr_path))
        else:
            if avg_f1 > top5_avg_models[0][0]:
                min_item = heapq.heappop(top5_avg_models)

                if os.path.exists(min_item[2]):
                    os.remove(min_item[2])

                torch.save(model.state_dict(), curr_path)
                heapq.heappush(top5_avg_models, (avg_f1, epoch, curr_path))

                logger.log(f"  >>> Top 5 updated. Removed {min_item[1]}")

        # Checkpoint
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'selection_domains': SELECTION_DOMAINS,
            'top5': top5_avg_models
        }, latest_ckpt_path)

    logger.log("Fine-tuning Finished.")

    # ========================================================
    # Final Test
    # ========================================================
    test_loaders = {}

    for i, (ds_name, ds_root) in enumerate(zip(args.datasets, args.dataset_roots)):
        try:
            test_data = myDataLoader.Dataset("test", file_root=ds_root, transform=valDataset)

            test_loaders[ds_name] = {
                'loader': torch.utils.data.DataLoader(
                    test_data,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=4,
                    pin_memory=True
                ),
                'id': i
            }

        except Exception as e:
            logger.log(f"⚠️ Could not load Test set for {ds_name}: {e}")

    if len(test_loaders) == 0:
        logger.log("No test data found. Exiting.")
        logger.close()
        return

    if not top5_avg_models:
        raise RuntimeError("No four-domain validation checkpoint is available for final testing.")
    best_score, best_epoch, ckpt_path = max(top5_avg_models, key=lambda item: (item[0], -item[1]))
    ckpt_name = os.path.basename(ckpt_path)
    logger.log(
        f"Final checkpoint: {ckpt_name} (epoch {best_epoch}, "
        f"four-domain validation Avg F1: {best_score:.4f})"
    )
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict, strict=True)

    _, test_avg = evaluate(args, test_loaders, model, logger, mode='Test')
    logger.log(f"Checkpoint {ckpt_name} | Test Avg F1: {test_avg:.4f}")

    logger.log("\nAll Done.")
    logger.close()


if __name__ == '__main__':
    parser = ArgumentParser()

    parser.add_argument('--datasets', nargs='+', default=["LEVIR", "WHU", "HT-CD", "NIR", "XiongAn"])

    parser.add_argument('--dataset_roots', nargs='+', default=[
        './data/LEVIR-CD',
        './data/WHU-CD',
        './data/HTCD',
        './data/VisNIR-HCD',
        './data/XiongAn',
    ])

    # 微调配置
    parser.add_argument(
        '--weights',
        type=str,
        default='./checkpoints/basiscd_main/swa_best_model.pth'
    )

    parser.add_argument(
        '--savedir',
        default='./checkpoints/basiscd_main/finetune'
    )

    # BasisCD 模型配置：必须和预训练时保持一致
    parser.add_argument('--fpn_dim', type=int, default=256)
    parser.add_argument('--num_proto', type=int, default=8)
    parser.add_argument('--proto_temperature', type=float, default=0.1)

    # 微调建议 10 epoch
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--max_epochs', type=int, default=10)

    parser.add_argument('--sample_weights', nargs='+', type=float, default=[0.2, 0.15, 0.20, 0.3, 0.15])

    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--inWidth', type=int, default=256)
    parser.add_argument('--inHeight', type=int, default=256)

    parser.add_argument('--onGPU', default=True, type=lambda x: (str(x).lower() == 'true'))
    parser.add_argument('--seed', type=int, default=2333)

    args = parser.parse_args()
    main(args)
