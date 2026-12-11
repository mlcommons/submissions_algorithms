import math

import torch
from torch.optim import Optimizer


def _prefer_cuda_bf16(device: torch.device) -> bool:
    """Return True only when CUDA hardware natively supports BF16 (e.g. Ampere+ Tensor Cores)."""
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        major, _ = torch.cuda.get_device_capability(device)
        return major >= 8


def all_grads_finite(dense_grads: list[torch.Tensor]) -> bool:
    """Check whether all dense gradients are finite with at most one device sync."""
    if not dense_grads:
        return True
    if hasattr(torch, "_foreach_norm") and len({g.device for g in dense_grads}) == 1:
        try:
            norms = torch._foreach_norm(dense_grads)
            return bool(torch.stack([torch.isfinite(n) for n in norms]).all().item())
        except (RuntimeError, TypeError):
            pass
    return all(bool(torch.isfinite(g).all()) for g in dense_grads)


_all_grads_finite = all_grads_finite


def newton_schulz_orthogonalize(matrix, steps=5, eps=1e-7):
    """Numerically safer Newton-Schulz orthogonalization of a 2D matrix without host sync."""
    if matrix.ndim != 2:
        raise ValueError("Expected a 2D matrix.")
    if matrix.numel() == 0:
        return torch.zeros_like(matrix)

    original_dtype = matrix.dtype
    x = matrix.float()

    # Work with the smaller Gram matrix.
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T

    # Pure tensor validity check avoids GPU->CPU synchronization (.item()).
    norm = torch.linalg.vector_norm(x)
    valid = torch.isfinite(norm) & (norm > eps)
    x = torch.where(valid, x / norm.clamp_min(eps), torch.zeros_like(x))

    # After unit Frobenius normalization, run NS matmuls in native Tensor-Core precision on CUDA.
    if x.is_cuda:
        ns_dtype = torch.bfloat16 if _prefer_cuda_bf16(x.device) else torch.float16
        x = x.to(dtype=ns_dtype)

    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(int(steps)):
        gram = x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, poly, x, beta=a, alpha=1.0)

    if transposed:
        x = x.T

    return x.to(dtype=original_dtype)


class TITAN(Optimizer):
    """
    Hybrid spectral-adaptive optimizer:
      * Matrix branch (2D parameters by default, or >=2D when conv_mode=True):
        exponential momentum + quintic Newton-Schulz orthogonalization with
        aspect-ratio scaling.
      * Adaptive branch (non-matrix shapes, embeddings/heads, or matrix_mode=False):
        bias-corrected FP32 Adam-style update with decoupled weight decay.
      * Supports per-param-group overrides (`matrix_mode`, `conv_mode`, `matrix_scale`),
        explicit `exclude_matrix_params`, and `TITAN.build_param_groups(model)`.

    Sparse gradients are rejected. The class follows the torch.optim.Optimizer
    interface and supports closures, AMP GradScaler, and LR schedulers.
    """

    def __init__(
        self,
        params,
        lr=1e-3,
        weight_decay=0.01,
        betas=(0.9, 0.999),
        eps=1e-8,
        ns_steps=5,
        matrix_mode=True,
        conv_mode=False,
        matrix_scale=True,
        max_grad_norm=None,
        exclude_matrix_params=None,
    ):
        if lr <= 0:
            raise ValueError("lr must be positive.")
        if weight_decay < 0:
            raise ValueError("weight_decay must be non-negative.")
        if eps <= 0:
            raise ValueError("eps must be positive.")
        if ns_steps < 0:
            raise ValueError("ns_steps must be non-negative.")
        if not (0 <= betas[0] < 1 and 0 <= betas[1] < 1):
            raise ValueError("betas must be in [0, 1).")
        if max_grad_norm is not None and max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive.")

        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "matrix_mode": bool(matrix_mode),
            "conv_mode": bool(conv_mode),
            "matrix_scale": bool(matrix_scale),
        }
        super().__init__(params, defaults)

        self.beta1, self.beta2 = betas
        self.eps = eps
        self.ns_steps = ns_steps
        self.matrix_mode = bool(matrix_mode)
        self.conv_mode = bool(conv_mode)
        self.matrix_scale = bool(matrix_scale)
        self.max_grad_norm = max_grad_norm
        self._excluded_param_ids = (
            {id(p) for p in exclude_matrix_params}
            if exclude_matrix_params is not None
            else set()
        )

    @staticmethod
    def build_param_groups(
        model,
        weight_decay=0.01,
        conv_mode=False,
        exclude_embeddings=True,
        exclude_heads=True,
        exclude_names=(),
    ):
        """
        Split model parameters into matrix-orthogonalized and Adam-fallback groups.

        Embeddings, 1D tensors (biases/norms), and detected output classifier/LM heads
        are routed to `matrix_mode=False` (bias-corrected Adam branch), while remaining
        2D hidden weights (and optionally >=2D conv kernels when `conv_mode=True`) use
        Newton-Schulz orthogonalization.
        """
        excluded_ids = set()
        head_names = {
            "head", "lm_head", "mlp_head", "fc", "classifier", "out_proj", "output"
        }
        linear_names = [
            mod_name for mod_name, mod in model.named_modules()
            if isinstance(mod, torch.nn.Linear)
        ]
        last_linear_name = linear_names[-1] if linear_names else None

        for mod_name, mod in model.named_modules():
            is_embed = exclude_embeddings and isinstance(mod, torch.nn.Embedding)
            leaf = mod_name.split(".")[-1].lower()
            is_head = (
                exclude_heads
                and isinstance(mod, torch.nn.Linear)
                and (leaf in head_names or mod_name == last_linear_name)
            )
            if is_embed or is_head:
                for p in mod.parameters(recurse=False):
                    excluded_ids.add(id(p))

        matrix_params = []
        adaptive_params = []
        seen = set()

        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            name_lower = name.lower()
            name_match = any(pat.lower() in name_lower for pat in exclude_names)
            is_matrix_shape = p.ndim == 2 or (conv_mode and p.ndim > 2)
            if is_matrix_shape and id(p) not in excluded_ids and not name_match:
                matrix_params.append(p)
            else:
                adaptive_params.append(p)

        groups = []
        if matrix_params:
            groups.append(
                {
                    "params": matrix_params,
                    "weight_decay": weight_decay,
                    "matrix_mode": True,
                    "conv_mode": bool(conv_mode),
                }
            )
        if adaptive_params:
            groups.append(
                {
                    "params": adaptive_params,
                    "weight_decay": weight_decay,
                    "matrix_mode": False,
                    "conv_mode": False,
                }
            )
        return groups

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        dense_params: list[torch.Tensor] = []
        dense_grads: list[torch.Tensor] = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError(
                        "TITAN requires dense gradients. "
                        "Use sparse=False for embedding layers."
                    )
                dense_params.append(p)
                dense_grads.append(p.grad)

        if not dense_params:
            return loss

        all_finite = all_grads_finite(dense_grads)
        if self.max_grad_norm is not None:
            clip_targets = (
                dense_params
                if all_finite
                else [p for p in dense_params if torch.isfinite(p.grad).all()]
            )
            if clip_targets:
                torch.nn.utils.clip_grad_norm_(clip_targets, self.max_grad_norm)

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            group_matrix_mode = group.get("matrix_mode", self.matrix_mode)
            group_conv_mode = group.get("conv_mode", self.conv_mode)
            group_matrix_scale = group.get("matrix_scale", self.matrix_scale)

            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if not all_finite and not torch.isfinite(g).all():
                    continue

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(
                        p, dtype=torch.float32,
                        memory_format=torch.preserve_format
                    )
                    state["v"] = torch.zeros_like(
                        p, dtype=torch.float32,
                        memory_format=torch.preserve_format
                    )

                state["step"] += 1
                t = state["step"]
                g32 = g.float()
                m, v = state["m"], state["v"]

                m.mul_(self.beta1).add_(g32, alpha=1.0 - self.beta1)
                v.mul_(self.beta2).addcmul_(
                    g32, g32, value=1.0 - self.beta2
                )

                use_matrix = (
                    group_matrix_mode
                    and id(p) not in self._excluded_param_ids
                    and (p.ndim == 2 or (group_conv_mode and p.ndim > 2))
                )
                if use_matrix:
                    mat = m.reshape(m.shape[0], -1) if m.ndim > 2 else m
                    update = newton_schulz_orthogonalize(
                        mat, steps=self.ns_steps, eps=self.eps
                    ).float()
                    if group_matrix_scale:
                        rows, cols = mat.shape
                        scale = math.sqrt(max(1.0, rows / max(1, cols)))
                        update.mul_(scale)
                    if m.ndim > 2:
                        update = update.reshape_as(p)
                else:
                    m_hat = m / (1.0 - self.beta1 ** t)
                    v_hat = v / (1.0 - self.beta2 ** t)
                    update = m_hat / (v_hat.sqrt() + self.eps)

                if wd != 0:
                    p.mul_(1.0 - lr * wd)
                p.add_(update.to(dtype=p.dtype), alpha=-lr)

        return loss
