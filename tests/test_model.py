import torch

from src.training.model import CriteoEmbeddingNet


def _build_small_model() -> CriteoEmbeddingNet:
    return CriteoEmbeddingNet(
        num_numeric=13,
        num_categorical=26,
        hash_buckets=64,
        embedding_dim=4,
        hidden_dims=[32, 16],
        dropout=0.1,
    )


def test_forward_batch_shape_and_finite_outputs() -> None:
    torch.manual_seed(0)
    model = _build_small_model().eval()
    x_num = torch.randn(8, 13)
    x_cat = torch.randint(0, 64, (8, 26), dtype=torch.long)

    with torch.no_grad():
        logits = model(x_num, x_cat)

    assert logits.shape == (8,)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_forward_single_row_in_eval_mode() -> None:
    torch.manual_seed(0)
    model = _build_small_model().eval()
    x_num = torch.randn(1, 13)
    x_cat = torch.randint(0, 64, (1, 26), dtype=torch.long)

    with torch.no_grad():
        logits = model(x_num, x_cat)

    assert logits.shape == (1,)
    prob = torch.sigmoid(logits).item()
    assert 0.0 <= prob <= 1.0


def test_backward_pass_populates_gradients() -> None:
    torch.manual_seed(0)
    model = _build_small_model().train()
    x_num = torch.randn(4, 13)
    x_cat = torch.randint(0, 64, (4, 26), dtype=torch.long)
    y = torch.tensor([0.0, 1.0, 0.0, 1.0])

    logits = model(x_num, x_cat)
    loss = torch.nn.BCEWithLogitsLoss()(logits, y)
    loss.backward()

    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
