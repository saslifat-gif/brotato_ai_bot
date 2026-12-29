import torch

from tools.launch.bull_population import encode, generate, pack


def test_separate_threat_order_and_padding():
    p, a = pack([(None, [500, 400, 0, 0, 1000, 800, 450, .5, 50], [
        [700, 400, 0, 0, 40, 1, 1],
        [500, 480, 10, 0, 30, 1, 0],
        [400, 400, 0, 100, 40, 1, 1]])])
    x = encode(p, a)[0]
    torch.testing.assert_close(x[5:9], torch.tensor([-.1, 0, 0, .1]))
    torch.testing.assert_close(x[25:29], torch.tensor([0., .1, .01, 0]))
    assert not x[13:25].any()
    assert not x[29:].any()
    pp, aa = generate((p, a), 256)
    assert (aa[..., :2] >= 0).all() and (aa[..., :2] <= pp[:, None, 4:6]).all()
    assert not aa[:, 3:].any()
    assert torch.unique(encode(pp, aa)[:, 5:9], dim=0).size(0) == 256
