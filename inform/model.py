"""Model class transcribed from p03k_train_fmg2b_large_8corpus.py, same weight names."""
from pathlib import Path
import torch
from torch import nn

class MultiRegionInSARTransformer(nn.Module):
    def __init__(
        self,
        time_dim,
        d_model,
        n_heads,
        n_layers,
        ff_dim,
        latent_dim,
        dropout=0.10,
    ):
        super().__init__()

        self.physical_projection = nn.Linear(3, d_model)

        self.time_projection = nn.Sequential(
            nn.Linear(time_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
        )

        self.embedding_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, latent_dim),
        )

        self.decoder = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        displacement,
        time_features,
        original_observed,
        model_available,
    ):
        physical = torch.stack(
            [
                displacement,
                original_observed.to(displacement.dtype),
                model_available.to(displacement.dtype),
            ],
            dim=-1,
        )

        h = (
            self.physical_projection(physical)
            + self.time_projection(time_features)
        )

        h = self.encoder(h)
        prediction = self.decoder(h).squeeze(-1)

        weights = model_available.to(h.dtype).unsqueeze(-1)

        pooled = (
            (h * weights).sum(dim=1)
            / weights.sum(dim=1).clamp_min(1.0)
        )

        embedding = self.embedding_head(pooled)

        return prediction, embedding



def load_checkpoint(path, device="cpu"):
    """Load an InFORM checkpoint using its saved architecture and weights."""
    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except TypeError as e:
        raise RuntimeError("PyTorch with weights_only support is required for safe loading") from e
    cfg = payload["model"]
    net = MultiRegionInSARTransformer(
        time_dim=len(payload["time_feature_names"]), d_model=int(cfg["d_model"]),
        n_heads=int(cfg["heads"]), n_layers=int(cfg["layers"]),
        ff_dim=int(cfg["ff_dim"]), latent_dim=int(cfg["latent_dim"]),
        dropout=float(cfg.get("dropout", 0.1)),
    )
    net.load_state_dict(payload["state_dict"], strict=True)
    net.to(device).eval()
    return net, payload
