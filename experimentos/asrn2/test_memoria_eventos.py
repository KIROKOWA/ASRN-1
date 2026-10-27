"""Tests for isolated event-memory experiment (not production ASRN)."""
import importlib.util
from pathlib import Path
import pytest
import torch

path = Path(__file__).resolve().with_name("memoria_eventos.py")
spec = importlib.util.spec_from_file_location("memoria_eventos", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
MemoriaEventos = module.MemoriaEventos

@pytest.mark.parametrize("length", [1, 7, 8, 9, 24])
def test_identity_initialization(length):
    torch.manual_seed(0)
    model = MemoriaEventos(12, intervalo=8)
    x = torch.randn(2, length, 12)
    torch.testing.assert_close(model(x), x, atol=0, rtol=0)

def test_causal():
    torch.manual_seed(1)
    model = MemoriaEventos(12, intervalo=4, candidatos=3)
    with torch.no_grad():
        model.puerta.fill_(1)
    a = torch.randn(2, 21, 12)
    b = a.clone()
    b[:, 14:] += torch.randn_like(b[:, 14:]) * 10
    torch.testing.assert_close(model(a)[:, :14], model(b)[:, :14], atol=1e-6, rtol=1e-6)

def test_gradients():
    model = MemoriaEventos(8, intervalo=2, candidatos=2)
    with torch.no_grad():
        model.puerta.fill_(1)
    x = torch.randn(2, 12, 8, requires_grad=True)
    model(x).square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert model.consulta.weight.grad is not None

def test_invalid_configuration():
    with pytest.raises(ValueError):
        MemoriaEventos(0)
