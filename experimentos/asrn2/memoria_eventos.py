# Copyright 2026 Alexis Calvario
# Licensed under the Apache License, Version 2.0
"""ASRN 2 experimental event memory (CPU/PyTorch research reference).

This is deliberately NOT wired into production ASRN. It uses a linear scan
over prior event anchors; it is a correctness baseline, NOT O(1) generation.
All reads are strictly causal. A new semantic index is required for scaling.
"""
import torch
from torch import nn
from torch.nn import functional as F


class MemoriaEventos(nn.Module):
    """Contextual event anchors + semantic retrieval + multiscale elapsed-time decay.

    Input/output: h [batch, length, dim]. Completed event anchors only.
    The initial residual contribution is zero, preserving baseline behavior.
    """

    def __init__(self, dim: int, intervalo: int = 8, candidatos: int = 4,
                 escalas: int = 3):
        super().__init__()
        if dim < 1 or intervalo < 1 or candidatos < 1 or escalas < 1:
            raise ValueError("dim, intervalo, candidatos y escalas deben ser positivos")
        self.intervalo = intervalo
        self.candidatos = candidatos
        self.norm = nn.LayerNorm(dim)
        self.consulta = nn.Linear(dim, dim, bias=False)
        self.clave = nn.Linear(dim, dim, bias=False)
        self.valor = nn.Linear(dim, dim, bias=False)
        self.salida = nn.Linear(dim, dim, bias=False)
        self.log_tasas = nn.Parameter(torch.linspace(-3., 0., escalas))
        self.pesos_escalas = nn.Parameter(torch.zeros(escalas))
        self.puerta = nn.Parameter(torch.zeros(()))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if h.ndim != 3 or h.shape[-1] != self.norm.normalized_shape[0]:
            raise ValueError("h debe ser [lote, longitud, dim]")
        _, longitud, dim = h.shape
        if longitud == 0:
            return h
        x = self.norm(h)
        q = F.normalize(self.consulta(x), dim=-1, eps=1e-6)
        k = F.normalize(self.clave(x), dim=-1, eps=1e-6)
        v = self.valor(x)
        pasos = []
        # At t, only positions ending COMPLETED blocks are available.
        anclas = []
        for t in range(longitud):
            if t > 0 and t % self.intervalo == 0:
                anclas.append(t - 1)
            if not anclas:
                pasos.append(torch.zeros_like(h[:, t, :]))
                continue
            indices = torch.tensor(anclas, device=h.device, dtype=torch.long)
            sim = torch.einsum("bd,bmd->bm", q[:, t], k.index_select(1, indices))
            n = min(self.candidatos, sim.shape[-1])
            puntuacion, lugares = sim.topk(n, dim=-1)
            val = v.index_select(1, indices)
            idx = lugares.unsqueeze(-1).expand(-1, -1, dim)
            elegidos = val.gather(1, idx)
            tiempos = (t - indices[lugares]).to(h.dtype)
            tasas = F.softplus(self.log_tasas).to(h.dtype)
            mezcla = torch.softmax(self.pesos_escalas, dim=0).to(h.dtype)
            decaimiento = (torch.exp(-tiempos.unsqueeze(-1) * tasas) * mezcla).sum(-1)
            pesos = torch.softmax(puntuacion, dim=-1) * decaimiento
            pesos = pesos / pesos.sum(-1, keepdim=True).clamp_min(1e-8)
            pasos.append((pesos.unsqueeze(-1) * elegidos).sum(1))
        memoria = torch.stack(pasos, dim=1)
        return h + torch.tanh(self.puerta) * self.salida(memoria)
