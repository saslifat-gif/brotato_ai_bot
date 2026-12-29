import torch

from tools.launch.bull_arena import simulate


def test_contact_and_blast_are_counted_once():
    p = torch.tensor([[500., 500., 0., 0., 2048., 1536., 450., 1., 30.]])
    actors = torch.tensor([[[550., 500., 0., 0., 40., 30., 1.],
                            [560., 500., 0., 0., 40., 31., 1.],
                            [560., 500., 0., 0., 40., 1., 0.]]])
    scores = simulate(p, actors, 8)
    torch.testing.assert_close(scores[0, 4], torch.tensor([-.3, 1., 1.]))
    torch.testing.assert_close(scores[0, 3], torch.zeros(3))


def test_walls_and_padding():
    p = torch.tensor([[24., 500., 0., 0., 2048., 1536., 450., 1., 30.]])
    actors = torch.tensor([[[24., 500., 0., 0., 0., 0., 0.],
                            [-30., 500., 0., 0., 40., 1., 1.]]])
    torch.testing.assert_close(simulate(p, actors, 4), torch.zeros(1, 9, 3))
