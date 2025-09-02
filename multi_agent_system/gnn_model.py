#!/usr/bin/env python3
# gnn_model.py — Heterogeneous GAT for LogiQA graphs (device-safe, backward-compatible)
# - Node types: 'p' (premise), 'q' (question), 'o' (option)
# - Edges: any (src, rel, dst) among these types (e.g., ('p','MENTIONS','o'), ('q','QO','o'), ...)
# - Readout: per-option MLP over 'o' node embeddings → 4 logits → softmax
#
# Backward-compat with older trainer:
#   GraphQAGNN(in_dim=768, ...)   # single int for all node types
# Newer style:
#   GraphQAGNN(in_dims={'p':768,'q':768,'o':768}, ...)

from typing import Dict, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATConv


class MLP(nn.Module):
    def __init__(self, in_dim: int, hid: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hid, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GraphQAGNN(nn.Module):
    """
    Heterogeneous GAT model for MCQ graph reasoning.

    Args:
        in_dims: dict of input dims per node type, e.g. {'p':768, 'q':768, 'o':768}
        in_dim:  single int to use for all node types (backward-compatible)
        hid:     hidden size for all node representations
        layers:  number of hetero-conv layers (>=1)
        heads:   attention heads per relation in GATConv
        dropout: dropout after message passing
    """
    def __init__(
        self,
        in_dims: Optional[Dict[str, int]] = None,
        in_dim: Optional[int] = None,   # <-- backward-compat
        hid: int = 256,
        layers: int = 2,
        heads: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        assert layers >= 1, "layers must be >= 1"

        # Resolve input dims
        if in_dims is None:
            if in_dim is None:
                raise ValueError("Provide either in_dims={'p':..,'q':..,'o':..} or in_dim=<int>.")
            # default node types with shared size
            in_dims = {'p': in_dim, 'q': in_dim, 'o': in_dim}
        else:
            # ensure required keys exist; fill missing with the first provided dim
            base_dim = next(iter(in_dims.values()))
            in_dims = {'p': in_dims.get('p', base_dim),
                       'q': in_dims.get('q', base_dim),
                       'o': in_dims.get('o', base_dim)}

        self.node_types = tuple(sorted(in_dims.keys()))  # e.g., ('o','p','q')
        self.in_dims = dict(in_dims)
        self.hid = int(hid)
        self.layers = int(layers)
        self.heads = int(heads)
        self.dropout = float(dropout)

        # Per-type input projection to common hidden size
        self.node_in = nn.ModuleDict({
            nt: nn.Linear(self.in_dims[nt], self.hid) for nt in self.node_types
        })

        # HeteroConv layers (lazily built in forward to adapt to provided edge types)
        self.convs = nn.ModuleList([None for _ in range(self.layers)])

        # Per-option readout (applied row-wise to 'o' node embeddings)
        self.readout = MLP(self.hid, self.hid, 1, dropout=self.dropout)

        # Residual + norm per layer
        self.res_proj = nn.ModuleList([
            nn.Linear(self.hid, self.hid) for _ in range(self.layers)
        ])
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(self.hid) for _ in range(self.layers)
        ])

        self.act = nn.ReLU(inplace=True)
        self.dropout_layer = nn.Dropout(self.dropout)

    # ------------------------- helpers -------------------------

    def _ensure_hetero_layer(
        self,
        layer_idx: int,
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
        device: torch.device,
    ):
        """
        Build HeteroConv for a given layer if not built, based on available edge types.
        Each relation uses a GATConv with (hid -> hid) dimensions.
        """
        if self.convs[layer_idx] is not None:
            self.convs[layer_idx] = self.convs[layer_idx].to(device)
            return

        convs = {}
        for etype, ei in (edge_index_dict or {}).items():
            if not isinstance(etype, tuple) or len(etype) != 3:
                continue
            src, rel, dst = etype
            if src not in self.node_types or dst not in self.node_types:
                continue
            out_per_head = self.hid // self.heads if self.hid % self.heads == 0 else self.hid
            convs[etype] = GATConv(
                in_channels=(self.hid, self.hid),
                out_channels=out_per_head,
                heads=self.heads,
                dropout=self.dropout,
                add_self_loops=False,
                bias=True,
            )

        if not convs:
            self.convs[layer_idx] = nn.Identity().to(device)
        else:
            self.convs[layer_idx] = HeteroConv(convs, aggr='sum').to(device)

    def _project_inputs(
        self,
        x_dict: Dict[str, torch.Tensor],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """
        Project input features per node type to hidden size and co-locate on device.
        """
        h = {}
        for nt, x in (x_dict or {}).items():
            if x is None:
                continue
            if not isinstance(x, torch.Tensor):
                raise TypeError(f"x_dict['{nt}'] must be a Tensor, got {type(x)}")
            if x.dim() != 2:
                x = x.view(x.size(0), -1)
            if nt not in self.node_in:
                raise KeyError(f"Unexpected node type '{nt}' (have {list(self.node_in.keys())})")
            x = x.to(device, non_blocking=True)
            h[nt] = self.act(self.node_in[nt](x))
        return h

    def _unify_edges_device(
        self,
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
        device: torch.device,
    ) -> Dict[Tuple[str, str, str], torch.Tensor]:
        """
        Move every edge_index tensor to the model device.
        """
        fixed = {}
        for et, ei in (edge_index_dict or {}).items():
            fixed[et] = ei.to(device, non_blocking=True) if isinstance(ei, torch.Tensor) else ei
        return fixed

    # ------------------------- forward -------------------------

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
    ):
        """
        Args:
            x_dict: node-type -> [N_type, in_dim] float tensors (for 'p','q','o')
            edge_index_dict: (src, rel, dst) -> [2, E] long tensors

        Returns:
            probs:  [4] or [B, 4]   (softmax over options)
            logits: [4] or [B, 4]   (pre-softmax)
        """
        model_dev = next(self.parameters()).device

        # 1) Inputs → hidden, device-safe
        h = self._project_inputs(x_dict, model_dev)

        # 2) Edge indices on device
        edge_index_dict = self._unify_edges_device(edge_index_dict, model_dev)

        # 3) Multi-layer message passing
        x_in = h
        for li in range(self.layers):
            self._ensure_hetero_layer(li, edge_index_dict, model_dev)
            conv = self.convs[li]

            if isinstance(conv, nn.Identity):
                x_out = {nt: x_in.get(nt, None) for nt in self.node_types}
            else:
                x_out = conv(x_in, edge_index_dict)

            new_dict = {}
            for nt in self.node_types:
                xv = x_out.get(nt, x_in.get(nt, None))
                if xv is None:
                    continue
                if isinstance(xv, torch.Tensor) and xv.device != model_dev:
                    xv = xv.to(model_dev, non_blocking=True)
                xin_nt = x_in.get(nt, None)
                if xin_nt is not None:
                    xv = self.layer_norms[li](xv + self.res_proj[li](xin_nt))
                xv = self.dropout_layer(self.act(xv))
                new_dict[nt] = xv
            x_in = new_dict

        # 4) Readout from 'o'
        if 'o' not in x_in or not isinstance(x_in['o'], torch.Tensor):
            raise RuntimeError("Missing option node embeddings under key 'o'.")
        opt_h = x_in['o'].to(model_dev, non_blocking=True)

        if opt_h.dim() != 2:
            opt_h = opt_h.view(opt_h.size(0), -1)
        N = opt_h.size(0)

        if N % 4 == 0:
            B = N // 4
            opt_h_ = opt_h.view(B, 4, self.hid)
            logits = self.readout(opt_h_).squeeze(-1)  # [B, 4]
            probs = torch.softmax(logits, dim=-1)
            return probs, logits
        else:
            if N != 4:
                raise RuntimeError(f"Expected 4 option nodes or multiples of 4 per batch, got {N}.")
            logits = self.readout(opt_h).squeeze(-1)    # [4]
            probs = torch.softmax(logits, dim=-1)
            return probs, logits
