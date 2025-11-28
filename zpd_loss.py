import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ZPDLoss(nn.Module):
    def __init__(self,
                 embedding_size: int,
                 num_classes: int,
                 epsilon: float = 1e-6,
                 wfar: float = 0.8,
                 wfrr: float = 0.2):
        super().__init__()

        self.embedding_size = embedding_size
        self.num_classes = num_classes
        self.epsilon = epsilon
        self.wfar = wfar
        self.wfrr = wfrr

        self.proxies = nn.Parameter(torch.Tensor(num_classes, embedding_size))
        nn.init.kaiming_uniform_(self.proxies, a=math.sqrt(5))

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        batch_size = embeddings.size(0)
        if embeddings.ndim != 2 or embeddings.size(1) != self.embedding_size:
            raise ValueError(f"Embeddings shape mismatch: expected ({batch_size}, {self.embedding_size}), got {embeddings.shape}")
        if labels.ndim != 1 or labels.size(0) != batch_size:
            raise ValueError(f"Labels shape mismatch: expected ({batch_size}), got {labels.shape}")
        if labels.max() >= self.num_classes or labels.min() < 0:
            raise ValueError(f"Labels out of bounds: max={labels.max()}, min={labels.min()}, num_classes={self.num_classes}")

        z_norm = F.normalize(embeddings, p=2, dim=1)
        p_norm = F.normalize(self.proxies, p=2, dim=1)
        scaled_similarities = torch.matmul(z_norm, p_norm.t())
        
        one_hot_labels = F.one_hot(labels, num_classes=self.num_classes).float()
        impostor_mask = 1.0 - one_hot_labels
        
        s_gen = (scaled_similarities * one_hot_labels).sum(dim=1)
        s_imp = scaled_similarities[impostor_mask.bool()]
        
        if s_gen.numel() == 0 or s_imp.numel() < 2:
            print("Warning: ZPDLoss encountered insufficient samples for statistics. Returning zero loss.")
            return torch.tensor(0.0, requires_grad=True, device=embeddings.device, dtype=embeddings.dtype)
        
        mu_gen = s_gen.mean()
        std_gen = s_gen.std(unbiased=True)
        mu_imp = s_imp.mean()
        std_imp = s_imp.std(unbiased=True)
        
        decidability = torch.abs(mu_imp - mu_gen) / (torch.sqrt(0.5 * (std_gen**2 + std_imp**2)) + self.epsilon)
        
        far = (s_imp > 0.5).float().mean()
        frr = (s_gen <= 0.5).float().mean()
        
        lamb_penalty = far * self.wfar
        goat_penalty = frr * self.wfrr
        erro = lamb_penalty + goat_penalty
        
        loss = erro / decidability        
        log_loss = torch.log(1 + loss)

        return log_loss