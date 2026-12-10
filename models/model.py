import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.autograd import Function


class DSBNContext:

    def __init__(self):
        self.current_id = 0

    def set_id(self, id_val):
        self.current_id = int(id_val)


class DomainSpecificBatchNorm2d(nn.Module):
    def __init__(self, num_features, num_domains, context):
        super().__init__()
        self.context = context
        self.bns = nn.ModuleList([
            nn.BatchNorm2d(num_features) for _ in range(num_domains)
        ])

    def forward(self, x):
        return self.bns[self.context.current_id](x)


class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd=1.0):
    return GradReverse.apply(x, lambd)



class ChangePrototypeMemory(nn.Module):

    def __init__(
        self,
        dim,
        num_proto=8,
        temperature=0.1,
        num_groups=3,
        residual_scale=0.25,
        dataset_to_group=None
    ):
        super().__init__()
        self.dim = dim
        self.num_proto = num_proto
        self.temperature = temperature
        self.num_groups = num_groups
        self.residual_scale = residual_scale

        self.change_proto = nn.Parameter(torch.randn(num_proto, dim))
        self.unchange_proto = nn.Parameter(torch.randn(num_proto, dim))
        self.change_proto_residual = nn.Parameter(torch.randn(num_groups, num_proto, dim))
        self.unchange_proto_residual = nn.Parameter(torch.randn(num_groups, num_proto, dim))

        nn.init.normal_(self.change_proto, std=0.02)
        nn.init.normal_(self.unchange_proto, std=0.02)
        nn.init.normal_(self.change_proto_residual, std=0.005)
        nn.init.normal_(self.unchange_proto_residual, std=0.005)

        if dataset_to_group is None:
            dataset_to_group = [0, 0, 1, 2, 2]
        group_map = torch.tensor(dataset_to_group, dtype=torch.long)
        self.register_buffer("dataset_to_group", group_map, persistent=False)

    def _group_id(self, dataset_id):
        if dataset_id is None:
            return 0
        if isinstance(dataset_id, torch.Tensor):
            dataset_id = int(dataset_id.item())
        else:
            dataset_id = int(dataset_id)

        if dataset_id < 0 or dataset_id >= self.dataset_to_group.numel():
            dataset_id = 0

        gid = int(self.dataset_to_group[dataset_id].item())
        gid = max(0, min(gid, self.num_groups - 1))
        return gid

    def _get_group_prototypes(self, dataset_id):
        gid = self._group_id(dataset_id)
        pc = self.change_proto + self.residual_scale * self.change_proto_residual[gid]
        pu = self.unchange_proto + self.residual_scale * self.unchange_proto_residual[gid]
        return pc, pu

    def forward(self, feat, dataset_id=None):
        """
        feat: [B, C, H, W]
        return:
            proto_logits: [B, 1, H, W]
        """
        B, C, H, W = feat.shape

        x = feat.flatten(2).transpose(1, 2)  # [B, HW, C]
        x = F.normalize(x, dim=-1)

        change_proto, unchange_proto = self._get_group_prototypes(dataset_id)
        pc = F.normalize(change_proto, dim=-1)      # [K, C]
        pu = F.normalize(unchange_proto, dim=-1)    # [K, C]

        sim_c = torch.matmul(x, pc.t()) / self.temperature
        sim_u = torch.matmul(x, pu.t()) / self.temperature

        # multi-prototype log-sum-exp pooling
        score_c = torch.logsumexp(sim_c, dim=-1) * self.temperature
        score_u = torch.logsumexp(sim_u, dim=-1) * self.temperature

        proto_logits = (score_c - score_u).view(B, 1, H, W)
        return proto_logits

    def prototype_contrastive_loss(self, feat, target, max_samples=4096, dataset_id=None):
        """
        像素-原型监督对比损失。
        changed 像素靠近 changed prototypes；
        unchanged 像素靠近 unchanged prototypes。
        """
        B, C, H, W = feat.shape

        if target.dim() == 3:
            target = target.unsqueeze(1)

        target_small = F.interpolate(
            target.float(), size=(H, W), mode='nearest'
        ).view(-1)

        x = feat.permute(0, 2, 3, 1).reshape(-1, C)
        x = F.normalize(x, dim=-1)

        valid_idx = torch.arange(x.shape[0], device=x.device)

        pos_idx = valid_idx[target_small > 0.5]
        neg_idx = valid_idx[target_small <= 0.5]

        if len(pos_idx) == 0 and len(neg_idx) == 0:
            return feat.new_tensor(0.0)

        half = max_samples // 2
        selected = []

        if len(pos_idx) > 0:
            perm = torch.randperm(len(pos_idx), device=x.device)[:min(half, len(pos_idx))]
            selected.append(pos_idx[perm])

        if len(neg_idx) > 0:
            perm = torch.randperm(len(neg_idx), device=x.device)[:min(half, len(neg_idx))]
            selected.append(neg_idx[perm])

        if len(selected) == 0:
            return feat.new_tensor(0.0)

        selected = torch.cat(selected, dim=0)
        x_sel = x[selected]
        y_sel = target_small[selected].long()

        change_proto, unchange_proto = self._get_group_prototypes(dataset_id)
        pc = F.normalize(change_proto, dim=-1)
        pu = F.normalize(unchange_proto, dim=-1)

        logits_c = torch.matmul(x_sel, pc.t()) / self.temperature
        logits_u = torch.matmul(x_sel, pu.t()) / self.temperature

        all_logits = torch.cat([logits_u, logits_c], dim=1)
        log_all = torch.logsumexp(all_logits, dim=1)

        log_pos_u = torch.logsumexp(logits_u, dim=1)
        log_pos_c = torch.logsumexp(logits_c, dim=1)

        log_pos = torch.where(y_sel > 0, log_pos_c, log_pos_u)
        loss = -(log_pos - log_all).mean()
        return loss

    def prototype_regularization_loss(self):

        pc = F.normalize(self.change_proto, dim=-1)
        pu = F.normalize(self.unchange_proto, dim=-1)
        pc_res = F.normalize(
            self.change_proto.unsqueeze(0) + self.residual_scale * self.change_proto_residual,
            dim=-1
        )
        pu_res = F.normalize(
            self.unchange_proto.unsqueeze(0) + self.residual_scale * self.unchange_proto_residual,
            dim=-1
        )

        def diversity_loss(p):
            gram = torch.matmul(p, p.t())
            eye = torch.eye(gram.shape[0], device=gram.device)
            off_diag = gram * (1.0 - eye)
            return (off_diag ** 2).mean()

        loss_div = diversity_loss(pc) + diversity_loss(pu)
        for gid in range(self.num_groups):
            loss_div = loss_div + 0.5 * (
                diversity_loss(pc_res[gid]) + diversity_loss(pu_res[gid])
            )

        inter = torch.matmul(pc, pu.t())
        loss_sep = F.relu(inter - 0.1).mean()
        group_sep = pc.new_tensor(0.0)
        for gid in range(self.num_groups):
            group_inter = torch.matmul(pc_res[gid], pu_res[gid].t())
            group_sep = group_sep + F.relu(group_inter - 0.1).mean()

        residual_l2 = (
            self.change_proto_residual.pow(2).mean()
            + self.unchange_proto_residual.pow(2).mean()
        )

        return loss_div + loss_sep + 0.5 * group_sep + 0.01 * residual_l2


# ==============================================================================
# Group-Residual Prototype Calibration (GRP) prediction head
# ==============================================================================

class GRPPredictionHead(nn.Module):
    """Change prediction with group-residual prototypes and an auxiliary domain classifier."""

    def __init__(self, dim, num_datasets=5, num_proto=8, proto_temperature=0.1):
        super().__init__()

        self.prototype_memory = ChangePrototypeMemory(
            dim=dim,
            num_proto=num_proto,
            temperature=proto_temperature
        )

        self.conv_head = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, 1, 1)
        )

        self.proto_scale = nn.Parameter(torch.tensor(1.0))

        self.domain_classifier = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 2, num_datasets)
        )

    def forward(self, feat, grl_lambda=1.0, dataset_id=None):
        z_c = feat

        conv_logits = self.conv_head(z_c)
        proto_logits = self.prototype_memory(z_c, dataset_id=dataset_id)
        logits = conv_logits + self.proto_scale * proto_logits

        pooled = F.adaptive_avg_pool2d(z_c, 1).flatten(1)
        domain_logits = self.domain_classifier(grad_reverse(pooled, grl_lambda))

        return logits, z_c, domain_logits


class DWConvBNAct(nn.Module):

    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, act=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, in_ch, k, stride=s, padding=p, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch)
        ]
        if act:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)
class RPLCTModule(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        num_datasets=5,
        num_concepts=8,
        concept_dim=64,
        window_size=3,
        tau=0.07,
        use_dataset_concept_bias=True
    ):
        super().__init__()

        assert window_size in [1, 3, 5, 7], "window_size should be one of [1, 3, 5, 7]"
        assert window_size % 2 == 1, "window_size must be odd"

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_concepts = num_concepts
        self.concept_dim = concept_dim
        self.window_size = window_size
        self.num_neighbors = window_size * window_size
        self.tau = tau
        self.use_dataset_concept_bias = use_dataset_concept_bias

        self.gn_t1 = nn.GroupNorm(8, in_channels)
        self.gn_t2 = nn.GroupNorm(8, in_channels)

        gn_groups = 8 if concept_dim % 8 == 0 else 4
        self.concept_proj = nn.Sequential(
            nn.Conv2d(in_channels, concept_dim, 1, bias=False),
            nn.GroupNorm(gn_groups, concept_dim),
            nn.ReLU(inplace=True)
        )

        self.concept_pivots = nn.Parameter(torch.randn(num_concepts, concept_dim) * 0.02)

        self.dataset_concept_bias = nn.Embedding(num_datasets, num_concepts)
        nn.init.zeros_(self.dataset_concept_bias.weight)


        self.transition_proj = nn.Sequential(
            nn.Conv2d(num_concepts * num_concepts, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            DWConvBNAct(out_channels, out_channels, k=3, p=1)
        )

        self.raw_evidence = nn.Sequential(
            nn.Conv2d(in_channels * 4, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            DWConvBNAct(out_channels, out_channels, k=3, p=1)
        )

        self.evidence_gate = nn.Sequential(
            nn.Conv2d(out_channels + 1, out_channels, 1, bias=True),
            nn.Sigmoid()
        )

        self.fusion = DWConvBNAct(out_channels, out_channels, k=3, p=1)

    def _make_dataset_ids(self, dataset_id_scalar, b, device):
        if isinstance(dataset_id_scalar, int):
            d_ids = torch.full((b,), dataset_id_scalar, dtype=torch.long, device=device)
        elif isinstance(dataset_id_scalar, torch.Tensor):
            d_ids = torch.full((b,), int(dataset_id_scalar.item()), dtype=torch.long, device=device)
        else:
            d_ids = torch.full((b,), int(dataset_id_scalar), dtype=torch.long, device=device)

        d_ids = torch.clamp(d_ids, min=0, max=self.dataset_concept_bias.num_embeddings - 1)
        return d_ids

    def _concept_response(self, z, dataset_ids):
        """
        z: [B, D, H, W]
        return: A [B, K, H, W]
        """
        b, d, h, w = z.shape

        with torch.cuda.amp.autocast(enabled=False):
            z = z.float()
            z = F.normalize(z, p=2, dim=1)
            pivots = F.normalize(self.concept_pivots.float(), p=2, dim=1)

            logits = torch.einsum("bdhw,kd->bkhw", z, pivots) / max(self.tau, 1e-6)

            if self.use_dataset_concept_bias:
                bias = self.dataset_concept_bias(dataset_ids).float().view(
                    b, self.num_concepts, 1, 1
                )
                logits = logits + bias

            logits = torch.clamp(logits, -20.0, 20.0)
            a = F.softmax(logits, dim=1)

        return a

    def _local_concept_transition(self, a1, a2):
        """
        a1: [B, K, H, W]
        a2: [B, K, H, W]

        return:
            transition_flat: [B, K*K, H, W]
            same_mass:       [B, 1, H, W]
            change_mass:     [B, 1, H, W]
            match_entropy:   scalar
        """
        b, k, h, w = a1.shape

        if self.window_size == 1:
            a2_neighbors = a2.view(b, k, 1, h, w)
            match_weight = torch.ones(
                b, 1, h, w,
                device=a1.device,
                dtype=a1.dtype
            )
            match_entropy = torch.zeros((), device=a1.device, dtype=a1.dtype)

        else:
            pad = self.window_size // 2

            # [B, K*L, H*W]
            a2_unfold = F.unfold(a2, kernel_size=self.window_size, padding=pad)

            # [B, K, L, H, W]
            a2_neighbors = a2_unfold.view(b, k, self.num_neighbors, h, w)

            # local matching weight: [B, L, H, W]
            match_logits = torch.sum(a1.unsqueeze(2) * a2_neighbors, dim=1)
            match_logits = torch.clamp(match_logits / 0.2, -20.0, 20.0)
            match_weight = F.softmax(match_logits, dim=1)

            match_entropy = -torch.sum(
                match_weight * torch.log(match_weight + 1e-6),
                dim=1
            ).mean()

        # transition:
        # T_ij(p) = sum_q w(p,q) * A1_i(p) * A2_j(q)
        # [B, K, K, H, W]
        transition = torch.einsum(
            "bihw,bjlhw,blhw->bijhw",
            a1,
            a2_neighbors,
            match_weight
        ).contiguous()

        # diagonal mass: unchanged-like concept preservation
        # torch.diagonal -> [B, H, W, K]
        diag = torch.diagonal(transition, dim1=1, dim2=2)
        same_mass = diag.sum(dim=-1).unsqueeze(1)
        same_mass = torch.clamp(same_mass, min=0.0, max=1.0)
        change_mass = 1.0 - same_mass

        transition_flat = transition.view(b, k * k, h, w)
        return transition_flat, same_mass, change_mass, match_entropy

    def forward(self, t1, t2, dataset_id_scalar):
        t1n = self.gn_t1(t1)
        t2n = self.gn_t2(t2)
        b, c, h, w = t1n.shape

        dataset_ids = self._make_dataset_ids(dataset_id_scalar, b, t1.device)

        # 1. Shared concept projection
        z1 = self.concept_proj(t1n)
        z2 = self.concept_proj(t2n)

        # 2. Concept pivot responses
        a1 = self._concept_response(z1, dataset_ids)
        a2 = self._concept_response(z2, dataset_ids)

        # 3. Local concept transition
        transition_flat, same_mass, change_mass, match_entropy = self._local_concept_transition(a1, a2)

        # 4. Transition feature
        trans_feat = self.transition_proj(transition_flat.to(dtype=t1.dtype))

        # 5. Raw evidence residual
        raw_input = torch.cat([
            t1n,
            t2n,
            torch.abs(t1n - t2n),
            t1n * t2n
        ], dim=1)
        raw_feat = self.raw_evidence(raw_input)

        # change_mass 是 fp32，这里转成 trans_feat dtype
        gate = self.evidence_gate(
            torch.cat([trans_feat, change_mass.to(dtype=trans_feat.dtype)], dim=1)
        )

        out = trans_feat + gate * raw_feat
        out = self.fusion(out)

        # 6. Light regularization:
        # 防止所有 concept collapse 到一个 pivot。
        mean_a = 0.5 * (
            a1.mean(dim=(0, 2, 3)) + a2.mean(dim=(0, 2, 3))
        )
        balance_target = torch.full_like(mean_a, 1.0 / self.num_concepts)
        balance_loss = F.mse_loss(mean_a, balance_target)

        reg_loss = balance_loss + 0.05 * match_entropy

        return out, reg_loss
# ==============================================================================
# BasisCD Model
# ==============================================================================

class BasisCD(nn.Module):


    def __init__(self, num_datasets=5, fpn_dim=256, num_proto=8, proto_temperature=0.1):
        super().__init__()

        self.dsbn_context = DSBNContext()
        self.current_dataset_id = 0
        # ----------------------------------------------------------------------
        # Backbone
        # ----------------------------------------------------------------------
        try:
            weights = torchvision.models.RegNet_Y_800MF_Weights.IMAGENET1K_V1
            regnet = torchvision.models.regnet_y_800mf(weights=weights)
            print("Loaded ImageNet pretrained RegNetY-800MF weights.")
        except Exception as pretrained_error:
            print(
                "Warning: failed to load pretrained RegNetY-800MF weights; "
                f"using random initialization. Error: {pretrained_error}"
            )
            regnet = torchvision.models.regnet_y_800mf(weights=None)

        self.stem = regnet.stem
        self.block1 = regnet.trunk_output.block1   # 64,  1/4
        self.block2 = regnet.trunk_output.block2   # 144, 1/8
        self.block3 = regnet.trunk_output.block3   # 320, 1/16
        self.block4 = regnet.trunk_output.block4   # 784, 1/32

        # ----------------------------------------------------------------------
        # FPN
        # ----------------------------------------------------------------------
        self.fpn_c1 = nn.Conv2d(64, fpn_dim, 1)
        self.fpn_c2 = nn.Conv2d(144, fpn_dim, 1)
        self.fpn_c3 = nn.Conv2d(320, fpn_dim, 1)
        self.fpn_c4 = nn.Conv2d(784, fpn_dim, 1)

        self.diff_c1 = RPLCTModule(
            fpn_dim, fpn_dim,
            num_datasets=num_datasets,
            num_concepts=8,
            concept_dim=64,
            window_size=1
        )

        self.diff_c2 = RPLCTModule(
            fpn_dim, fpn_dim,
            num_datasets=num_datasets,
            num_concepts=8,
            concept_dim=64,
            window_size=1
        )

        self.diff_c3 = RPLCTModule(
            fpn_dim, fpn_dim,
            num_datasets=num_datasets,
            num_concepts=8,
            concept_dim=64,
            window_size=3
        )

        self.diff_c4 = RPLCTModule(
            fpn_dim, fpn_dim,
            num_datasets=num_datasets,
            num_concepts=8,
            concept_dim=64,
            window_size=3
        )


        self.dec4 = self._make_dec_mod(fpn_dim)
        self.dec3 = self._make_dec_mod(fpn_dim)
        self.dec2 = self._make_dec_mod(fpn_dim)
        self.dec1 = self._make_dec_mod(fpn_dim)


        self.head2 = nn.Conv2d(fpn_dim, 1, 1)
        self.head3 = nn.Conv2d(fpn_dim, 1, 1)
        self.head4 = nn.Conv2d(fpn_dim, 1, 1)

        self.cauproto_head = GRPPredictionHead(
            dim=fpn_dim,
            num_datasets=num_datasets,
            num_proto=num_proto,
            proto_temperature=proto_temperature
        )

        self._convert_dsbn(self, num_datasets)

    def _make_dec_mod(self, dim):
        return DWConvBNAct(dim, dim, k=3, p=1)
    def _convert_dsbn(self, module, num_domains):
        for name, child in module.named_children():
            if isinstance(child, nn.BatchNorm2d):
                dsbn = DomainSpecificBatchNorm2d(child.num_features, num_domains, self.dsbn_context)
                for i in range(num_domains):
                    dsbn.bns[i].load_state_dict(child.state_dict())
                setattr(module, name, dsbn)
            else:
                self._convert_dsbn(child, num_domains)

    def forward_backbone(self, x):
        x = self.stem(x)
        c1 = self.block1(x)
        c2 = self.block2(c1)
        c3 = self.block3(c2)
        c4 = self.block4(c3)
        return c1, c2, c3, c4

    def prototype_contrastive_loss(self, feat, target, max_samples=4096, dataset_id=None):
        if dataset_id is None:
            dataset_id = self.current_dataset_id
        return self.cauproto_head.prototype_memory.prototype_contrastive_loss(
            feat, target, max_samples=max_samples, dataset_id=dataset_id
        )

    def prototype_regularization_loss(self):
        return self.cauproto_head.prototype_memory.prototype_regularization_loss()

    def forward(self, t1, t2, dataset_id_scalar):
        if isinstance(dataset_id_scalar, torch.Tensor):
            dataset_id_int = int(dataset_id_scalar.item())
        else:
            dataset_id_int = int(dataset_id_scalar)

        self.current_dataset_id = dataset_id_int
        self.dsbn_context.set_id(dataset_id_int)

        input_size = t1.shape[2:]

        # ----------------------------------------------------------------------
        # Backbone
        # ----------------------------------------------------------------------
        t1_c1, t1_c2, t1_c3, t1_c4 = self.forward_backbone(t1)
        t2_c1, t2_c2, t2_c3, t2_c4 = self.forward_backbone(t2)

        # ----------------------------------------------------------------------
        # FPN
        # ----------------------------------------------------------------------
        f1_c1 = self.fpn_c1(t1_c1)
        f1_c2 = self.fpn_c2(t1_c2)
        f1_c3 = self.fpn_c3(t1_c3)
        f1_c4 = self.fpn_c4(t1_c4)

        f2_c1 = self.fpn_c1(t2_c1)
        f2_c2 = self.fpn_c2(t2_c2)
        f2_c3 = self.fpn_c3(t2_c3)
        f2_c4 = self.fpn_c4(t2_c4)


        d4, r4 = self.diff_c4(f1_c4, f2_c4, dataset_id_int)
        out4 = self.dec4(d4)

        out3_up = F.interpolate(out4, size=f1_c3.shape[2:], mode='bilinear', align_corners=False)
        d3, r3 = self.diff_c3(f1_c3, f2_c3, dataset_id_int)
        out3 = self.dec3(out3_up + d3)

        out2_up = F.interpolate(out3, size=f1_c2.shape[2:], mode='bilinear', align_corners=False)
        d2, r2 = self.diff_c2(f1_c2, f2_c2, dataset_id_int)
        out2 = self.dec2(out2_up + d2)

        out1_up = F.interpolate(out2, size=f1_c1.shape[2:], mode='bilinear', align_corners=False)
        d1, r1 = self.diff_c1(f1_c1, f2_c1, dataset_id_int)
        out1 = self.dec1(out1_up + d1)

        if self.training:
            logits_low, z_c, domain_logits = self.cauproto_head(
                out1, grl_lambda=1.0, dataset_id=dataset_id_int
            )

            out = F.interpolate(logits_low, size=input_size, mode='bilinear', align_corners=False)

            aux2 = F.interpolate(self.head2(out2), size=input_size, mode='bilinear', align_corners=False)
            aux3 = F.interpolate(self.head3(out3), size=input_size, mode='bilinear', align_corners=False)
            aux4 = F.interpolate(self.head4(out4), size=input_size, mode='bilinear', align_corners=False)

            rplct_reg = (r1 + r2 + r3 + r4) / 4.0

            aux_info = {
                "z_c": z_c,
                "domain_logits": domain_logits,
                "rplct_reg": rplct_reg
            }

            return out, f1_c4, f2_c4, [aux2, aux3, aux4], aux_info

        else:
            logits_low, _, _ = self.cauproto_head(
                out1, grl_lambda=0.0, dataset_id=dataset_id_int
            )
            out = F.interpolate(logits_low, size=input_size, mode='bilinear', align_corners=False)
            return out, f1_c4, f2_c4



