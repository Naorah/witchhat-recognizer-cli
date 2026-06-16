
def test_contrastive_loss():
    import torch
    from wha.training.losses import contrastive_loss, triplet_loss

    a = torch.randn(4, 8)
    p = a + 0.01
    n = torch.randn(4, 8)
    a = torch.nn.functional.normalize(a, dim=1)
    p = torch.nn.functional.normalize(p, dim=1)
    n = torch.nn.functional.normalize(n, dim=1)
    t_loss = triplet_loss(a, p, n)
    c_loss = contrastive_loss(a, p, n)
    assert t_loss.ndim == 0
    assert c_loss.ndim == 0
