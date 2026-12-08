import math

import numpy as np

from swarmscout.config import ArenaCfg, CommsCfg
from swarmscout.information import NO_INFO, InfoState, comm_graph, gossip
from swarmscout.world.arena import Arena

OPEN = Arena(ArenaCfg())
WALL = Arena(ArenaCfg(obstacles=((300, 0, 50, 650),)))  # full-height wall at x in [300, 350]


def _line(n, spacing=100.0):
    return np.column_stack([np.arange(n) * spacing + 10, np.full(n, 300.0)])


def test_graph_symmetric_no_self_loops_and_radius():
    pos = _line(5)
    adj = comm_graph(pos, np.ones(5, bool), CommsCfg(radius=100), OPEN)
    assert (adj == adj.T).all() and not adj.diagonal().any()
    assert adj[0, 1] and not adj[0, 2]


def test_radius_zero_and_infinite():
    pos = _line(5)
    assert not comm_graph(pos, np.ones(5, bool), CommsCfg(radius=0), OPEN).any()
    full = comm_graph(pos, np.ones(5, bool), CommsCfg(radius=math.inf), OPEN)
    assert full.sum() == 5 * 4


def test_dead_agents_have_no_links():
    adj = comm_graph(_line(3), np.array([True, False, True]), CommsCfg(radius=1000), OPEN)
    assert not adj[1].any() and not adj[:, 1].any() and adj[0, 2]


def test_wall_blocks_link_only_when_occluded():
    pos = np.array([[250.0, 300.0], [400.0, 300.0]])
    alive = np.ones(2, bool)
    assert not comm_graph(pos, alive, CommsCfg(radius=500, occlusion=True), WALL).any()
    assert comm_graph(pos, alive, CommsCfg(radius=500, occlusion=False), WALL)[0, 1]


def test_exactly_one_hop_per_step_on_a_line():
    n = 6
    pos = _line(n)
    adj = comm_graph(pos, np.ones(n, bool), CommsCfg(radius=100), OPEN)
    info = InfoState.empty(n)
    info.bel_pos[0] = [1.0, 2.0]
    info.bel_t[0] = 5
    rng = np.random.default_rng(0)
    for step in range(1, n):
        gossip(info, adj, rng, CommsCfg(radius=100))
        informed = info.bel_t > NO_INFO
        assert informed.sum() == step + 1, f"after {step} steps"
    assert np.allclose(info.bel_pos, [1.0, 2.0]) and (info.bel_t == 5).all()


def test_stale_never_overwrites_fresher_and_message_count():
    pos = _line(3)
    adj = comm_graph(pos, np.ones(3, bool), CommsCfg(radius=100), OPEN)  # 0-1-2 chain
    info = InfoState.empty(3)
    info.bel_t[:] = [10, 3, NO_INFO]
    info.bel_pos[:] = [[0, 0], [1, 1], [np.nan, np.nan]]
    msgs = gossip(info, adj, np.random.default_rng(0), CommsCfg(radius=100))
    # agent 0 keeps its fresher estimate; agent 1 adopts agent 0's; agent 2 gets agent 1's old one
    assert info.bel_t.tolist() == [10, 10, 3]
    assert np.allclose(info.bel_pos[2], [1, 1])
    # informed agents 0 and 1 broadcast: 0->1, 1->0, 1->2  (agent 2 uninformed sends nothing)
    assert msgs == 3


def test_message_loss_blocks_delivery_but_counts():
    pos = _line(2)
    adj = comm_graph(pos, np.ones(2, bool), CommsCfg(radius=100), OPEN)
    info = InfoState.empty(2)
    info.bel_t[0] = 1
    info.bel_pos[0] = [5, 5]
    msgs = gossip(info, adj, np.random.default_rng(0), CommsCfg(radius=100, p_loss=1.0))
    assert msgs == 1 and info.bel_t[1] == NO_INFO
