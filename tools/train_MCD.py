import os
import sys
import json
import math
import heapq
import random
from copy import deepcopy
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

try:
    from thop import profile, clever_format
    THOP_AVAILABLE = True
except ImportError:
    THOP_AVAILABLE = False

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from argparse import ArgumentParser

import dataset_MCD as myDataLoader
import Transforms_MCD as myTransforms
from metric_tool import ConfuseMatrixMeter

from models.model import BasisCD
from tools.SWP import strip_thop_buffers

CANONICAL_DOMAINS = ('LEVIR', 'WHU', 'HT-CD', 'NIR', 'XiongAn')
DOMAIN_TO_ID = {name: idx for idx, name in enumerate(CANONICAL_DOMAINS)}
SELECTION_DOMAINS = ('LEVIR', 'WHU', 'HT-CD', 'NIR')


def save_topk_manifest(savedir, topk_list):
    ranked = sorted(topk_list, key=lambda x: (-x[0], x[1]))
    manifest = {
        "selection_domains": list(SELECTION_DOMAINS),
        "checkpoints": [
            {
                "filename": os.path.basename(path),
                "epoch": int(epoch),
                "val_avg_f1_4domain": round(float(score), 6),
            }
            for score, epoch, path in ranked
        ],
    }
    manifest_path = os.path.join(savedir, "top5_checkpoints.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

# ==============================================================================
# Model Complexity
# ==============================================================================

def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def measure_model_complexity(model, args, logger=None):

    total_params = count_total_params(model)
    trainable_params = count_trainable_params(model)

    total_params_m = total_params / 1e6
    trainable_params_m = trainable_params / 1e6

    msg_params = (
        f"\nModel Parameters:\n"
        f"  Total Params:     {total_params_m:.2f} M\n"
        f"  Trainable Params: {trainable_params_m:.2f} M"
    )

    if logger is not None:
        logger.log(msg_params)
    else:
        print(msg_params)

    if not THOP_AVAILABLE:
        msg = "THOP is not installed. FLOPs are skipped. Please run: pip install thop"
        if logger is not None:
            logger.log(msg)
        else:
            print(msg)
        return

    device = next(model.parameters()).device

    dummy_t1 = torch.randn(
        1, 3, args.inHeight, args.inWidth,
        device=device
    )
    dummy_t2 = torch.randn(
        1, 3, args.inHeight, args.inWidth,
        device=device
    )
    dummy_dataset_id = 0

    try:
        # THOP may leave counters on submodules, so profile a disposable copy.
        flops, _ = profile(
            deepcopy(model).eval(),
            inputs=(dummy_t1, dummy_t2, dummy_dataset_id),
            verbose=False
        )

        flops_str = clever_format(flops, "%.2f")

        msg_flops = (
            f"Model Complexity for one image pair "
            f"({args.inHeight}x{args.inWidth}):\n"
            f"  FLOPs (THOP): {flops_str}\n"
        )

        if logger is not None:
            logger.log(msg_flops)
        else:
            print(msg_flops)

    except Exception as e:
        msg = f"Failed to calculate FLOPs with THOP: {e}"
        if logger is not None:
            logger.log(msg)
        else:
            print(msg)

# ==============================================================================
# Logger
# ==============================================================================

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


# ==============================================================================
# Infinite Loader
# ==============================================================================

class InfiniteLoader:


    def __init__(self, loader):
        self.loader = loader
        self.iterator = iter(loader)

    def next(self):
        try:
            batch = next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.loader)
            batch = next(self.iterator)
        return batch


# ==============================================================================
# Loss Functions
# ==============================================================================

def BCEDiceLoss(logits, targets):
    if targets.dim() == 3:
        targets = targets.unsqueeze(1)

    if targets.dtype != logits.dtype:
        targets = targets.type_as(logits)

    bce = F.binary_cross_entropy_with_logits(logits, targets)

    smooth = 1.0
    input_flat = torch.sigmoid(logits).view(-1)
    target_flat = targets.view(-1)

    intersection = (input_flat * target_flat).sum()
    dice = (2.0 * intersection + smooth) / (
        input_flat.sum() + target_flat.sum() + smooth
    )

    return bce + (1.0 - dice)


def BoundaryAwareLoss(logits, targets):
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

    smooth = 1.0
    input_flat = torch.sigmoid(logits).view(-1)
    target_flat = gt_float.view(-1)

    intersection = (input_flat * target_flat).sum()
    dice = (2.0 * intersection + smooth) / (
        input_flat.sum() + target_flat.sum() + smooth
    )

    return bce + (1.0 - dice)


def consistency_loss(t1_feat, t2_feat, target):

    if target.dim() == 3:
        target = target.unsqueeze(1)

    target_small = F.interpolate(
        target.float(),
        size=t1_feat.shape[2:],
        mode='nearest'
    )

    mask_unchanged = (target_small == 0).float()

    with torch.cuda.amp.autocast(enabled=False):
        t1_f = t1_feat.float()
        t2_f = t2_feat.float()
        sim = F.cosine_similarity(t1_f, t2_f, dim=1, eps=1e-6).unsqueeze(1)
        sim = torch.clamp(sim, -1.0, 1.0)

        loss = torch.sum((1.0 - sim) * mask_unchanged) / (
            torch.sum(mask_unchanged) + 1e-6
        )

    return loss




def get_model_output(model, pre_img, post_img, dataset_id):

    outputs = model(pre_img, post_img, dataset_id)

    if isinstance(outputs, (tuple, list)):
        if len(outputs) == 5:
            out, t1_c4, t2_c4, aux_list, aux_info = outputs
            return out, t1_c4, t2_c4, aux_list, aux_info
        elif len(outputs) == 3:
            out, t1_c4, t2_c4 = outputs
            return out, t1_c4, t2_c4, None, None

    raise RuntimeError(f"Unexpected model output format: {type(outputs)}")


def unpack_batch(batch, args):
    img = batch[0]
    target = batch[1]

    if args.onGPU:
        pre_img = img[:, 0:3].cuda(non_blocking=True)
        post_img = img[:, 3:6].cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
    else:
        pre_img = img[:, 0:3]
        post_img = img[:, 3:6]

    return pre_img, post_img, target



class DSDOState:


    def __init__(
        self,
        num_domains,
        ema_alpha=0.1,
        theta=2.0,
        worst_beta=0.3,
        worst_tau=0.5,
        dso_b=0.4,
        dso_tau=3.0,
        gamma_min=0.5,
        gamma_max=1.5,
        eps=1e-6
    ):
        self.num_domains = num_domains
        self.ema_alpha = ema_alpha
        self.theta = theta
        self.worst_beta = worst_beta
        self.worst_tau = worst_tau
        self.dso_b = dso_b
        self.dso_tau = dso_tau
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max
        self.eps = eps

        self.ema_losses = None
        self.last_losses = None

    def state_dict(self):
        return {
            "ema_losses": self.ema_losses,
            "last_losses": self.last_losses,
            "num_domains": self.num_domains,
            "ema_alpha": self.ema_alpha,
            "theta": self.theta,
            "worst_beta": self.worst_beta,
            "worst_tau": self.worst_tau,
            "dso_b": self.dso_b,
            "dso_tau": self.dso_tau,
            "gamma_min": self.gamma_min,
            "gamma_max": self.gamma_max,
            "eps": self.eps
        }

    def load_state_dict(self, state):
        self.ema_losses = state.get("ema_losses", None)
        self.last_losses = state.get("last_losses", None)

    @torch.no_grad()
    def get_weights(self, device):

        D = self.num_domains
        if self.ema_losses is None or self.last_losses is None:
            domain_weights = torch.ones(D, device=device)
            gamma = 1.0
            info = {
                "ratio": torch.ones(D, device=device),
                "sync_weights": domain_weights.clone(),
                "worst_weights": domain_weights.clone(),
                "C": 1.0,
                "gamma": gamma,
                "last_losses": torch.zeros(D, device=device),
                "ema_losses": torch.zeros(D, device=device)
            }
            return domain_weights, gamma, info

        ema_losses = self.ema_losses.to(device).float()
        last_losses = self.last_losses.to(device).float()


        # ----------------------------------------------------------
        ratio = last_losses / (ema_losses + self.eps)

        sync_weights = D * torch.softmax(ratio / self.theta, dim=0)

        worst_weights = D * torch.softmax(last_losses / self.worst_tau, dim=0)

        domain_weights = (
            (1.0 - self.worst_beta) * sync_weights
            + self.worst_beta * worst_weights
        )

        domain_weights = domain_weights / (domain_weights.mean() + self.eps)
        p_cur = torch.softmax(last_losses, dim=0)
        p_his = torch.softmax(ema_losses, dim=0)

        kl = torch.sum(p_cur * torch.log((p_cur + self.eps) / (p_his + self.eps)))
        C = 1.0 - kl

        gamma_tensor = 2.0 * torch.sigmoid((C - self.dso_b) * self.dso_tau)
        gamma = float(torch.clamp(gamma_tensor, self.gamma_min, self.gamma_max).item())

        info = {
            "ratio": ratio.detach(),
            "sync_weights": sync_weights.detach(),
            "worst_weights": worst_weights.detach(),
            "C": float(C.item()),
            "gamma": gamma,
            "last_losses": last_losses.detach(),
            "ema_losses": ema_losses.detach()
        }

        return domain_weights.detach(), gamma, info

    @torch.no_grad()
    def update(self, current_losses):
        current_losses = current_losses.detach().float()

        if self.ema_losses is None:
            self.ema_losses = current_losses.clone()
        else:
            self.ema_losses = self.ema_losses.to(current_losses.device)
            self.ema_losses = (
                self.ema_alpha * current_losses
                + (1.0 - self.ema_alpha) * self.ema_losses
            ).detach()

        self.last_losses = current_losses.detach()



def build_optimizer(model, args):

    shared_params = []
    domain_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        is_domain_param = (
            ".bns." in name
            or "domain_classifier" in name
        )

        if is_domain_param:
            domain_params.append(p)
        else:
            shared_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {
                "params": shared_params,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "name": "shared"
            },
            {
                "params": domain_params,
                "lr": args.lr * args.domain_lr_mult,
                "weight_decay": args.weight_decay,
                "name": "domain"
            }
        ]
    )

    return optimizer


def cosine_lr(base_lr, epoch, max_epochs, eta_min):
    if max_epochs <= 1:
        return base_lr

    return eta_min + 0.5 * (base_lr - eta_min) * (
        1.0 + math.cos(math.pi * epoch / max_epochs)
    )


def set_optimizer_lr(optimizer, base_lr, gamma, args):
    for group in optimizer.param_groups:
        if group.get("name", "") == "shared":
            group["lr"] = base_lr * gamma if args.use_shared_lr_gamma else base_lr
        else:
            group["lr"] = base_lr * args.domain_lr_mult

def compute_domain_train_loss(args, model, batch, dataset_id):

    pre_img, post_img, target = unpack_batch(batch, args)

    with autocast(enabled=args.onGPU):
        out, t1_c4, t2_c4, aux_list, aux_info = get_model_output(
            model, pre_img, post_img, dataset_id
        )

        loss_main = BoundaryAwareLoss(out, target)
        loss_cons = consistency_loss(t1_c4, t2_c4, target)

        loss_deep_sup = 0.0
        aux_weights = [0.5, 0.4, 0.3]

        if aux_list is not None:
            for i, aux_logit in enumerate(aux_list):
                loss_deep_sup = loss_deep_sup + aux_weights[i] * BCEDiceLoss(
                    aux_logit, target
                )

        if aux_info is not None:
            loss_proto = model.prototype_contrastive_loss(
                aux_info["z_c"],
                target,
                max_samples=args.proto_samples
            )

            B = aux_info["domain_logits"].shape[0]
            domain_target = torch.full(
                (B,),
                dataset_id,
                dtype=torch.long,
                device=aux_info["domain_logits"].device
            )

            loss_domain = F.cross_entropy(
                aux_info["domain_logits"],
                domain_target
            )

            loss_rplct_reg = aux_info.get("rplct_reg", out.new_tensor(0.0))

        else:
            loss_proto = out.new_tensor(0.0)
            loss_domain = out.new_tensor(0.0)
            loss_rplct_reg = out.new_tensor(0.0)

        loss_total = (
                loss_main
                + args.lambda_cons * loss_cons
                + loss_deep_sup
                + args.lambda_proto * loss_proto
                + args.lambda_domain * loss_domain
                + args.lambda_rplct_reg * loss_rplct_reg
        )

    loss_dict = {
        "total": float(loss_total.detach().item()),
        "main": float(loss_main.detach().item()),
        "cons": float(loss_cons.detach().item()),
        "proto": float(loss_proto.detach().item()),
        "domain": float(loss_domain.detach().item()),
        "rplct_reg": float(loss_rplct_reg.detach().item())
    }

    return loss_total, loss_dict



def train(
    args,
    train_loaders,
    model,
    optimizer,
    scaler,
    dsdo_state,
    epoch,
    logger
):
    model.train()

    infinite_loaders = [InfiniteLoader(loader) for loader in train_loaders]

    if args.steps_per_epoch > 0:
        steps_per_epoch = args.steps_per_epoch
    else:
        steps_per_epoch = max([len(loader) for loader in train_loaders])

    epoch_loss = 0.0
    avg_loss_meter = 0.0

    base_lr = cosine_lr(
        args.lr,
        epoch,
        args.max_epochs,
        args.eta_min
    )

    for step in range(steps_per_epoch):
        domain_batches = [
            infinite_loaders[d].next()
            for d in range(len(train_loaders))
        ]
        device = next(model.parameters()).device

        domain_weights, gamma, dsdo_info = dsdo_state.get_weights(device)

        set_optimizer_lr(
            optimizer,
            base_lr=base_lr,
            gamma=gamma,
            args=args
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)

        domain_loss_values = []
        domain_main_values = []
        domain_proto_values = []

        actual_domain_losses = []

        for d, batch in enumerate(domain_batches):
            loss_d, loss_dict = compute_domain_train_loss(
                args,
                model,
                batch,
                d
            )

            actual_domain_losses.append(loss_d.detach())

            weighted_loss = domain_weights[d] * loss_d / len(train_loaders)

            if torch.isnan(weighted_loss) or torch.isinf(weighted_loss):
                print(
                    f"\n[WARNING] NaN/Inf at Epoch {epoch}, "
                    f"Step {step}, Domain {d}. Skipped."
                )
                continue

            scaler.scale(weighted_loss).backward()

            domain_loss_values.append(loss_dict["total"])
            domain_main_values.append(loss_dict["main"])
            domain_proto_values.append(loss_dict["proto"])

        with autocast(enabled=args.onGPU):
            loss_proto_reg = args.lambda_proto_reg * model.prototype_regularization_loss()

        scaler.scale(loss_proto_reg).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        scaler.step(optimizer)
        scaler.update()
        if len(actual_domain_losses) == len(train_loaders):
            current_losses_tensor = torch.stack(actual_domain_losses, dim=0)
            dsdo_state.update(current_losses_tensor)

        mean_step_loss = (
            float(np.mean(domain_loss_values))
            if len(domain_loss_values) > 0
            else 0.0
        )

        epoch_loss += mean_step_loss

        avg_loss_meter = (
            avg_loss_meter * 0.9 + mean_step_loss * 0.1
            if step > 0
            else mean_step_loss
        )

        if step % args.print_freq == 0:
            w_str = ", ".join([
                f"{w:.2f}" for w in domain_weights.detach().cpu().tolist()
            ])

            if dsdo_info["last_losses"].sum().item() > 0:
                loss_str = ", ".join([
                    f"{v:.3f}" for v in dsdo_info["last_losses"].detach().cpu().tolist()
                ])
            else:
                loss_str = "init"

            print(
                f"\rEp:[{epoch}/{args.max_epochs}] "
                f"It:[{step}/{steps_per_epoch}] "
                f"Loss:{avg_loss_meter:.4f} "
                f"LR:{optimizer.param_groups[0]['lr']:.6f} "
                f"Gamma:{gamma:.2f} "
                f"W:[{w_str}] "
                f"PrevLoss:[{loss_str}] ",
                end=""
            )

    return epoch_loss / max(1, steps_per_epoch)
# ==============================================================================
# Evaluation
# ==============================================================================

@torch.no_grad()
def evaluate(args, loaders, model, logger, mode='Validation'):
    model.eval()
    results = {}

    logger.log("\n" + "-" * 20 + f" {mode} " + "-" * 20)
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
                target = target.cuda(non_blocking=True)
            else:
                pre = img[:, 0:3]
                post = img[:, 3:6]

            out, _, _, _, _ = get_model_output(model, pre, post, ds_id)

            pred = (out > 0).long()

            evaluator.update_cm(
                pr=pred.cpu().numpy(),
                gt=target.cpu().numpy()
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

        logger.log(
            f"{ds_name:<15} | {f1:.4f}   | {iou:.4f}   | {pre:.4f}   | {rec:.4f}"
        )

    f1_values = np.array([res['F1'] for res in results.values()])
    avg_f1 = float(np.mean(f1_values))
    min_f1 = float(np.min(f1_values))
    std_f1 = float(np.std(f1_values))
    harmonic_f1 = float(len(f1_values) / np.sum(1.0 / (f1_values + 1e-6)))

    robust_score = (
        avg_f1
        + args.robust_min_weight * min_f1
        - args.robust_std_weight * std_f1
    )

    logger.log("-" * len(header))
    logger.log(
        f"Avg F1: {avg_f1:.4f} | "
        f"Min F1: {min_f1:.4f} | "
        f"Std: {std_f1:.4f} | "
        f"Harmonic: {harmonic_f1:.4f} | "
        f"Robust: {robust_score:.4f}"
    )

    return results, avg_f1, robust_score


# ==============================================================================
# Save Helpers
# ==============================================================================

def save_topk_models(
    model,
    topk_list,
    score,
    epoch,
    save_path,
    logger,
    k=5,
    tag="TopK"
):
    if len(topk_list) < k:
        torch.save(model.state_dict(), save_path)
        heapq.heappush(topk_list, (score, epoch, save_path))
        logger.log(f"  >>> Saved to {tag} list")
    else:
        min_score, min_epoch, min_path = topk_list[0]

        if score > min_score:
            if os.path.exists(min_path):
                os.remove(min_path)
                logger.log(f"  >>> Removed epoch {min_epoch} from {tag}")

            heapq.heappop(topk_list)
            torch.save(model.state_dict(), save_path)
            heapq.heappush(topk_list, (score, epoch, save_path))

            logger.log(f"  >>> Added epoch {epoch} to {tag} ({score:.4f})")


# ==============================================================================
# Main
# ==============================================================================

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

    logger = SimpleLogger(
        os.path.join(args.savedir, 'log.txt'),
        resume=resume_mode
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not resume_mode:
        logger.log(f"Random seed: {args.seed}")

    # --------------------------------------------------------------------------
    # Transforms
    # --------------------------------------------------------------------------
    mean = [0.485, 0.456, 0.406, 0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225, 0.229, 0.224, 0.225]

    trainDataset_main = myTransforms.Compose([
        myTransforms.Normalize(mean=mean, std=std),
        myTransforms.Scale(args.inWidth, args.inHeight),
        myTransforms.RandomCropResize(int(7. / 224. * args.inWidth)),
        myTransforms.RandomFlip(),
        myTransforms.RandomExchange(),
        myTransforms.ToTensor()
    ])

    valDataset = myTransforms.Compose([
        myTransforms.Normalize(mean=mean, std=std),
        myTransforms.Scale(args.inWidth, args.inHeight),
        myTransforms.ToTensor()
    ])

    train_loaders = []

    if not resume_mode:
        logger.log("Loading Datasets...")

    for i, ds_root in enumerate(args.dataset_roots):
        ds = myDataLoader.Dataset(
            "train",
            file_root=ds_root,
            transform=trainDataset_main
        )

        if len(ds) == 0:
            raise ValueError(f"Empty dataset at {ds_root}")

        loader = torch.utils.data.DataLoader(
            ds,
            batch_size=args.batch_size_per_domain,
            shuffle=True,
            drop_last=True,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=True
        )

        train_loaders.append(loader)

        if not resume_mode:
            logger.log(
                f"  Train dataset {args.datasets[i]}: "
                f"{len(ds)} samples, {len(loader)} batches"
            )

    # --------------------------------------------------------------------------
    # Validation loaders (non-selection domains such as XiongAn are optional)
    # --------------------------------------------------------------------------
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
                "(logged for monitoring only; excluded from Top-5 checkpoint selection)."
            )

        val_data = myDataLoader.Dataset(
            "val",
            file_root=ds_root,
            transform=valDataset
        )

        val_loaders[ds_name] = {
            'loader': torch.utils.data.DataLoader(
                val_data,
                batch_size=args.eval_batch_size,
                shuffle=False,
                num_workers=4,
                pin_memory=True,
                persistent_workers=True
            ),
            'id': DOMAIN_TO_ID[ds_name]
        }

    # --------------------------------------------------------------------------
    # Model
    # --------------------------------------------------------------------------
    model = BasisCD(
        num_datasets=len(args.datasets),
        fpn_dim=args.fpn_dim,
        num_proto=args.num_proto,
        proto_temperature=args.proto_temperature
    )

    if args.onGPU:
        model = model.cuda()
    # --------------------------------------------------------------------------
    # Model Params and FLOPs
    # --------------------------------------------------------------------------
    measure_model_complexity(model, args, logger)
    optimizer = build_optimizer(model, args)
    scaler = GradScaler(enabled=args.onGPU)

    dsdo_state = DSDOState(
        num_domains=len(args.datasets),
        ema_alpha=args.dsdo_ema_alpha,
        theta=args.dsdo_theta,
        worst_beta=args.worst_beta,
        worst_tau=args.worst_tau,
        dso_b=args.dso_b,
        dso_tau=args.dso_tau,
        gamma_min=args.gamma_min,
        gamma_max=args.gamma_max
    )

    # --------------------------------------------------------------------------
    # Resume
    # --------------------------------------------------------------------------
    start_epoch = 0
    top5_avg_models = []

    if resume_mode:
        logger.log(f"\n>>> Found checkpoint at {latest_ckpt_path}. Resuming...")

        checkpoint = torch.load(latest_ckpt_path, map_location='cpu')
        if 'top5_avg_4domain' not in checkpoint:
            raise ValueError("This checkpoint does not use four-domain Top-5 selection. Use a new --savedir.")
        try:
            model.load_state_dict(strip_thop_buffers(checkpoint['model_state_dict']), strict=True)
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scaler.load_state_dict(checkpoint['scaler_state_dict'])

            if 'dsdo_state' in checkpoint:
                dsdo_state.load_state_dict(checkpoint['dsdo_state'])

            start_epoch = checkpoint['epoch']
            top5_avg_models = checkpoint['top5_avg_4domain']

            logger.log(
                f">>> Resumed from Epoch {start_epoch}. "
                f"Base LR: {args.lr:.6f}"
            )

        except Exception as e:
            logger.log(f"!!! Failed to resume: {e}. Starting from scratch.")
            start_epoch = 0

    # --------------------------------------------------------------------------
    # Training
    # --------------------------------------------------------------------------
    if not resume_mode:
        logger.log(
            f"Start BasisCD Training. "
            f"Epochs: {args.max_epochs}. "
            f"Batch/domain: {args.batch_size_per_domain}. "
            f"Effective batch/update: {args.batch_size_per_domain * len(args.datasets)}"
        )

        logger.log(
            f"Loss weights: cons={args.lambda_cons}, "
            f"proto={args.lambda_proto}, "
            f"domain={args.lambda_domain}, "
            f"proto_reg={args.lambda_proto_reg}"
        )

        logger.log(
            f"DSDO: ema_alpha={args.dsdo_ema_alpha}, theta={args.dsdo_theta}, "
            f"worst_beta={args.worst_beta}, worst_tau={args.worst_tau}, "
            f"use_shared_lr_gamma={args.use_shared_lr_gamma}"
        )

    for epoch in range(start_epoch, args.max_epochs):
        train_loss = train(
            args=args,
            train_loaders=train_loaders,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            dsdo_state=dsdo_state,
            epoch=epoch,
            logger=logger
        )

        base_lr = cosine_lr(args.lr, epoch, args.max_epochs, args.eta_min)

        logger.log(
            f"\nEpoch {epoch} Loss: {train_loss:.4f} | Base LR: {base_lr:.6f}"
        )

        val_results, avg_f1, robust_score = evaluate(
            args,
            val_loaders,
            model,
            logger,
            mode='Validation'
        )

        checkpoint_avg_datasets = ("LEVIR", "WHU", "HT-CD", "NIR")
        missing_datasets = [
            name for name in checkpoint_avg_datasets
            if name not in val_results
        ]
        if missing_datasets:
            raise ValueError(
                "Missing validation results for checkpoint selection: "
                + ", ".join(missing_datasets)
            )

        checkpoint_avg_f1 = float(np.mean([
            val_results[name]['F1'] for name in checkpoint_avg_datasets
        ]))
        logger.log(
            "Checkpoint Avg F1 (LEVIR/WHU/HT-CD/NIR, XiongAn excluded): "
            f"{checkpoint_avg_f1:.4f}"
        )
        avg_save_path = os.path.join(
            args.savedir,
            f"epoch_{epoch}_avg_{checkpoint_avg_f1:.4f}.pth"
        )

        save_topk_models(
            model=model,
            topk_list=top5_avg_models,
            score=checkpoint_avg_f1,
            epoch=epoch,
            save_path=avg_save_path,
            logger=logger,
            k=5,
            tag="Top5-Avg"
        )
        save_topk_manifest(args.savedir, top5_avg_models)

        # ----------------------------------------------------------------------
        # Save latest checkpoint
        # ----------------------------------------------------------------------
        checkpoint_dict = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'dsdo_state': dsdo_state.state_dict(),
            'top5_avg_4domain': top5_avg_models
        }

        torch.save(checkpoint_dict, latest_ckpt_path)

    # --------------------------------------------------------------------------
    # Final Test
    # --------------------------------------------------------------------------
    logger.log("\n" + "=" * 30 + " Training Finished. Starting FINAL TEST " + "=" * 30)

    test_loaders = {}

    for i, (ds_name, ds_root) in enumerate(zip(args.datasets, args.dataset_roots)):
        try:
            test_data = myDataLoader.Dataset(
                "test",
                file_root=ds_root,
                transform=valDataset
            )

            test_loaders[ds_name] = {
                'loader': torch.utils.data.DataLoader(
                    test_data,
                    batch_size=args.eval_batch_size,
                    shuffle=False,
                    num_workers=4,
                    pin_memory=True,
                    persistent_workers=True
                ),
                'id': i
            }

        except Exception as e:
            logger.log(f"⚠️ Could not load Test set for {ds_name}: {e}")

    if len(test_loaders) == 0:
        logger.log("No test data found.")
        logger.close()
        return

    checkpoints_to_test = set()

    for score, ep, path in top5_avg_models:
        if os.path.exists(path):
            checkpoints_to_test.add(path)

    sorted_ckpts = sorted(list(checkpoints_to_test))

    logger.log(f"Testing {len(sorted_ckpts)} checkpoints...")

    for ckpt_path in sorted_ckpts:
        ckpt_name = os.path.basename(ckpt_path)
        logger.log(f"\n>>> Loading: {ckpt_name}")

        try:
            checkpoint = torch.load(ckpt_path, map_location='cpu')

            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint

            model.load_state_dict(strip_thop_buffers(state_dict), strict=True)

            test_results, test_avg, test_robust = evaluate(
                args,
                test_loaders,
                model,
                logger,
                mode='Test'
            )

            logger.log(
                f"Checkpoint {ckpt_name} | "
                f"Test Avg F1: {test_avg:.4f} | "
                f"Test Robust: {test_robust:.4f}"
            )

        except Exception as e:
            logger.log(f"Error testing {ckpt_name}: {e}")

    logger.log("\nAll Done.")
    logger.close()


# ==============================================================================
# Args
# ==============================================================================

if __name__ == '__main__':
    parser = ArgumentParser()

    parser.add_argument(
        '--datasets',
        nargs='+',
        default=["LEVIR", "WHU", "HT-CD", "NIR", "XiongAn"]
    )

    parser.add_argument(
        '--dataset_roots',
        nargs='+',
        default=[
            './data/LEVIR-CD',
            './data/WHU-CD',
            './data/HTCD',
            './data/VisNIR-HCD',
            './data/XiongAn',
        ]
    )

    # --------------------------------------------------------------------------
    # Batch
    # --------------------------------------------------------------------------
    parser.add_argument('--batch_size_per_domain', type=int, default=32)
    parser.add_argument('--eval_batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=4)

    # 每个 epoch 的同步更新次数。
    # 0 表示自动使用 max(len(loader_d))。
    parser.add_argument('--steps_per_epoch', type=int, default=200)

    # --------------------------------------------------------------------------
    # Training
    # --------------------------------------------------------------------------
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--eta_min', type=float, default=1e-6)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--domain_lr_mult', type=float, default=1.0)
    parser.add_argument('--max_epochs', type=int, default=200)

    parser.add_argument('--inWidth', type=int, default=256)
    parser.add_argument('--inHeight', type=int, default=256)

    # --------------------------------------------------------------------------
    # Model
    # --------------------------------------------------------------------------
    parser.add_argument('--fpn_dim', type=int, default=256)
    parser.add_argument('--num_proto', type=int, default=8)
    parser.add_argument('--proto_temperature', type=float, default=0.1)
    parser.add_argument('--proto_samples', type=int, default=4096)

    # --------------------------------------------------------------------------
    # Loss weights
    # --------------------------------------------------------------------------
    parser.add_argument('--lambda_cons', type=float, default=0.1)
    parser.add_argument('--lambda_proto', type=float, default=0.05)
    parser.add_argument('--lambda_domain', type=float, default=0.005)
    parser.add_argument('--lambda_proto_reg', type=float, default=0.001)

    # --------------------------------------------------------------------------
    # DSDO
    # --------------------------------------------------------------------------
    parser.add_argument('--dsdo_ema_alpha', type=float, default=0.1)
    parser.add_argument('--dsdo_theta', type=float, default=2.0)
    parser.add_argument('--worst_beta', type=float, default=0.3)
    parser.add_argument('--worst_tau', type=float, default=0.5)

    parser.add_argument('--use_shared_lr_gamma', default=True, type=lambda x: (str(x).lower() == 'true'))
    parser.add_argument('--dso_b', type=float, default=0.4)
    parser.add_argument('--dso_tau', type=float, default=3.0)
    parser.add_argument('--gamma_min', type=float, default=0.5)
    parser.add_argument('--gamma_max', type=float, default=1.5)

    parser.add_argument('--robust_min_weight', type=float, default=0.2)
    parser.add_argument('--robust_std_weight', type=float, default=0.5)
    parser.add_argument('--print_freq', type=int, default=20)

    parser.add_argument('--savedir', default='./checkpoints/basiscd_main')
    parser.add_argument('--seed', type=int, default=2023)

    parser.add_argument(
        '--onGPU',
        default=True,
        type=lambda x: (str(x).lower() == 'true')
    )
    parser.add_argument('--lambda_rplct_reg', type=float, default=0.005)
    args = parser.parse_args()
    main(args)
