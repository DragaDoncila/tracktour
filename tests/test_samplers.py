"""Tests for edge sampling strategies."""

import networkx as nx
import pytest

from tracktour._napari.track_annotator.samplers import (
    DUCBEdgeSampler,
    RandomEdgeSampler,
    TrajectoryEdgeSampler,
)

# ---------------------------------------------------------------------------
# Shared fixtures for DUCBEdgeSampler
# ---------------------------------------------------------------------------


@pytest.fixture
def simple_graph():
    """Four solution edges with one feature column 'score'."""
    g = nx.DiGraph()
    g.add_edge(0, 4, score=0.9)
    g.add_edge(1, 5, score=0.1)
    g.add_edge(2, 6, score=0.5)
    g.add_edge(3, 7, score=0.3)
    return g


@pytest.fixture
def two_arm_graph():
    """Four edges with two feature columns."""
    g = nx.DiGraph()
    g.add_edge(0, 4, score=0.9, rank=3)
    g.add_edge(1, 5, score=0.1, rank=0)
    g.add_edge(2, 6, score=0.5, rank=2)
    g.add_edge(3, 7, score=0.3, rank=1)
    return g


# ---------------------------------------------------------------------------
# RandomEdgeSampler
# ---------------------------------------------------------------------------


class TestRandomEdgeSampler:
    """Tests for RandomEdgeSampler."""

    @pytest.fixture
    def edges(self):
        g = nx.DiGraph()
        g.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 4)])
        return g

    def test_current_returns_tuple(self, edges):
        sampler = RandomEdgeSampler(edges, seed=0)
        edge = sampler.current()
        assert isinstance(edge, tuple)
        assert len(edge) == 2

    def test_total_count(self, edges):
        sampler = RandomEdgeSampler(edges, seed=0)
        assert sampler.total_count() == 4

    def test_current_index_starts_at_zero(self, edges):
        sampler = RandomEdgeSampler(edges, seed=0)
        assert sampler.current_index() == 0

    def test_next_advances_and_returns_edge(self, edges):
        sampler = RandomEdgeSampler(edges, seed=0)
        assert sampler.current_index() == 0
        next_edge = sampler.next()
        assert sampler.current_index() == 1
        assert next_edge == sampler.current()

    def test_next_returns_none_at_end(self, edges):
        sampler = RandomEdgeSampler(edges, seed=0)
        for _ in range(edges.number_of_edges() - 1):
            assert sampler.next() is not None
        assert sampler.next() is None

    def test_previous_goes_back_and_returns_edge(self, edges):
        sampler = RandomEdgeSampler(edges, seed=0)
        sampler.next()
        sampler.next()
        assert sampler.current_index() == 2
        prev_edge = sampler.previous()
        assert sampler.current_index() == 1
        assert prev_edge == sampler.current()

    def test_previous_returns_none_at_start(self, edges):
        sampler = RandomEdgeSampler(edges, seed=0)
        assert sampler.previous() is None
        assert sampler.current_index() == 0

    def test_at_start(self, edges):
        sampler = RandomEdgeSampler(edges, seed=0)
        assert sampler.at_start()
        sampler.next()
        assert not sampler.at_start()
        sampler.previous()
        assert sampler.at_start()

    def test_at_end(self, edges):
        sampler = RandomEdgeSampler(edges, seed=0)
        assert not sampler.at_end()
        for _ in range(edges.number_of_edges() - 1):
            sampler.next()
        assert sampler.at_end()

    def test_single_edge(self):
        g = nx.DiGraph()
        g.add_edge(0, 1)
        sampler = RandomEdgeSampler(g, seed=0)
        assert sampler.at_start()
        assert sampler.at_end()
        assert sampler.current() == (0, 1)
        assert sampler.next() is None
        assert sampler.previous() is None


# ---------------------------------------------------------------------------
# DUCBEdgeSampler
# ---------------------------------------------------------------------------


def test_ducb_current_returns_tuple(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    edge = sampler.current()
    assert isinstance(edge, tuple)
    assert len(edge) == 2


def test_ducb_total_count(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    assert sampler.total_count() == 4


def test_ducb_current_index_starts_at_zero(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    assert sampler.current_index() == 0


def test_ducb_at_start_initially(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    assert sampler.at_start()


def test_ducb_not_at_end_initially_with_multiple_edges(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    assert not sampler.at_end()


def test_ducb_single_edge_at_start_and_end():
    g = nx.DiGraph()
    g.add_edge(0, 1, score=0.5)
    sampler = DUCBEdgeSampler(g, {"score": True})
    assert sampler.at_start()
    assert sampler.at_end()
    assert sampler.next() is None
    assert sampler.previous() is None


def test_ducb_ascending_first_edge_has_smallest_score(simple_graph):
    # ascending=True: smallest score first (edge with score=0.1, u=1, v=5)
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    assert sampler.current() == (1, 5)


def test_ducb_descending_first_edge_has_largest_score(simple_graph):
    # ascending=False: largest score first (edge with score=0.9, u=0, v=4)
    sampler = DUCBEdgeSampler(simple_graph, {"score": False})
    assert sampler.current() == (0, 4)


def test_ducb_next_advances_index(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    sampler.next()
    assert sampler.current_index() == 1


def test_ducb_next_returns_edge_tuple(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    edge = sampler.next()
    assert isinstance(edge, tuple)
    assert len(edge) == 2


def test_ducb_previous_returns_none_at_start(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    assert sampler.previous() is None
    assert sampler.current_index() == 0


def test_ducb_previous_goes_back(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    first_edge = sampler.current()
    sampler.next()
    prev = sampler.previous()
    assert prev == first_edge
    assert sampler.current_index() == 0


def test_ducb_previous_replays_history_not_rerun_ucb(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    first_edge = sampler.current()
    sampler.next()
    second_edge = sampler.current()
    # go back then forward — must return the same edges
    sampler.previous()
    assert sampler.current() == first_edge
    sampler.next()
    assert sampler.current() == second_edge


def test_ducb_exhaust_all_edges_returns_none(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    for _ in range(simple_graph.number_of_edges() - 1):
        result = sampler.next()
        assert result is not None
    assert sampler.next() is None


def test_ducb_at_end_after_exhausting_all_edges(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    for _ in range(simple_graph.number_of_edges() - 1):
        sampler.next()
    assert sampler.at_end()


def test_ducb_visits_all_edges_exactly_once(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    seen = {sampler.current()}
    while not sampler.at_end():
        seen.add(sampler.next())
    assert seen == set(simple_graph.edges())


def test_ducb_n_incremented_at_selection_not_at_reward(simple_graph):
    # N is incremented when an arm is selected (first edge picked in __init__)
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    assert sampler.discounted_arm_played["score"] == 1.0  # from the initial pick
    # provide_reward does not change N
    sampler.provide_reward(1.0)
    assert sampler.discounted_arm_played["score"] == 1.0


def test_ducb_provide_reward_updates_s(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    sampler.provide_reward(1.0)
    assert sampler.discounted_arm_rewards["score"] == 1.0


def test_ducb_provide_reward_zero_updates_s_to_zero(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    sampler.provide_reward(0.0)
    assert sampler.discounted_arm_rewards["score"] == 0.0
    assert (
        sampler.discounted_arm_played["score"] == 1.0
    )  # play count from selection, unchanged by reward


def test_ducb_n_and_s_discounted_on_next_call(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    gamma = sampler._gamma
    assert sampler.discounted_arm_played["score"] == 1.0
    sampler.provide_reward(1.0)
    sampler.next()
    # discount applied before next UCB round: N * gamma, then +1 for new selection
    assert sampler.discounted_arm_played["score"] == pytest.approx(gamma + 1.0)
    assert sampler.discounted_arm_rewards["score"] == pytest.approx(gamma)


def test_ducb_two_arms_each_played_before_ucb(two_arm_graph):
    # Both arms have N=0 at start, so each is played once before UCB kicks in
    sampler = DUCBEdgeSampler(two_arm_graph, {"score": True, "rank": True})
    _, arm0, _ = sampler._history[0]
    sampler.next()
    _, arm1, _ = sampler._history[1]
    assert {arm0, arm1} == {"score", "rank"}


def test_ducb_provide_reward_stores_in_history(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    sampler.provide_reward(1.0)
    assert sampler._history[0][2] == 1.0


def test_ducb_provide_reward_same_value_is_noop(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    sampler.provide_reward(1.0)
    rewards_before = sampler.discounted_arm_rewards["score"]
    sampler.provide_reward(1.0)
    assert sampler.discounted_arm_rewards["score"] == rewards_before


def test_ducb_retroactive_reward_sets_dirty_flag(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    sampler.provide_reward(1.0)
    sampler.next()
    sampler.provide_reward(0.0)
    sampler.previous()
    # back at position 0, which is not at the frontier
    sampler.provide_reward(0.0)  # change from 1.0 to 0.0
    assert sampler._history_dirty


def test_ducb_retroactive_reward_same_value_does_not_set_dirty(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    sampler.provide_reward(1.0)
    sampler.next()
    sampler.previous()
    sampler.provide_reward(1.0)  # same value — no change
    assert not sampler._history_dirty


def test_ducb_recompute_clears_dirty_flag(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    sampler.provide_reward(1.0)
    sampler.next()
    sampler.previous()
    sampler.provide_reward(0.0)
    assert sampler._history_dirty
    sampler.next()  # advances to frontier, triggering recompute
    sampler.next()  # now at new frontier: recompute should have run
    assert not sampler._history_dirty


def test_ducb_recompute_bandit_state_matches_incremental(simple_graph):
    # Build a sampler the normal incremental way
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    sampler.provide_reward(1.0)
    sampler.next()
    sampler.provide_reward(0.0)
    incremental_played = dict(sampler.discounted_arm_played)
    incremental_rewards = dict(sampler.discounted_arm_rewards)

    # Force a full recompute and check it matches
    sampler._recompute_bandit_state()
    assert sampler.discounted_arm_played == pytest.approx(incremental_played)
    assert sampler.discounted_arm_rewards == pytest.approx(incremental_rewards)


def test_ducb_empty_bandit_arms_raises():
    g = nx.DiGraph()
    g.add_edge(0, 1, score=0.5)
    with pytest.raises(ValueError):
        DUCBEdgeSampler(g, {})


# ---------------------------------------------------------------------------
# TrajectoryEdgeSampler
# ---------------------------------------------------------------------------

# Shared graphs for trajectory tests


def _linear_graph():
    """0→1→2→3 (single trajectory, no divisions)."""
    g = nx.DiGraph()
    g.add_edges_from([(0, 1), (1, 2), (2, 3)])
    return g


def _division_graph():
    """0→1→2 and 1→3 (one division at node 1)."""
    g = nx.DiGraph()
    g.add_edges_from([(0, 1), (1, 2), (1, 3)])
    return g


def _two_root_graph():
    """Two independent chains: 0→1→2 and 3→4→5."""
    g = nx.DiGraph()
    g.add_edges_from([(0, 1), (1, 2), (3, 4), (4, 5)])
    return g


def test_trajectory_visits_all_edges():
    sampler = TrajectoryEdgeSampler(_linear_graph(), seed=0)
    assert sampler.total_count() == 3


def test_trajectory_linear_order_is_root_to_leaf():
    sampler = TrajectoryEdgeSampler(_linear_graph(), seed=0)
    edges = [sampler.current()]
    for _ in range(sampler.total_count() - 1):
        sampler.next()
        edges.append(sampler.current())
    assert edges == [(0, 1), (1, 2), (2, 3)]


def test_trajectory_division_first_edge_is_root():
    sampler = TrajectoryEdgeSampler(_division_graph(), seed=0)
    assert sampler.current()[0] == 0


def test_trajectory_division_second_edge_continues_from_first_child():
    # After (0,1), the next edge should start from 1 (the child).
    sampler = TrajectoryEdgeSampler(_division_graph(), seed=0)
    first = sampler.current()
    sampler.next()
    second = sampler.current()
    assert first == (0, 1)
    assert second[0] == 1  # continues down from node 1


def test_trajectory_division_deferred_branch_visited_last():
    # After the first branch (0→1→child_a), the deferred child_b is visited.
    sampler = TrajectoryEdgeSampler(_division_graph(), seed=0)
    edges = [sampler.current()]
    for _ in range(sampler.total_count() - 1):
        sampler.next()
        edges.append(sampler.current())
    # All three edges must appear; first two must share a source node
    assert len(edges) == 3
    assert edges[0] == (0, 1)
    assert edges[1][0] == 1
    assert edges[2][0] == 1
    assert edges[1][1] != edges[2][1]  # two different children of node 1


def test_trajectory_two_roots_each_trajectory_is_contiguous():
    # One root's chain should appear consecutively, then the other's.
    sampler = TrajectoryEdgeSampler(_two_root_graph(), seed=0)
    edges = [sampler.current()]
    for _ in range(sampler.total_count() - 1):
        sampler.next()
        edges.append(sampler.current())
    # Edges from each root form contiguous blocks
    root_a = edges[0][0]  # whichever root came first
    root_b = 3 if root_a == 0 else 0
    first_half = [e for e in edges if e[0] in (root_a, root_a + 1)]
    second_half = [e for e in edges if e[0] in (root_b, root_b + 1)]
    assert len(first_half) == 2
    assert len(second_half) == 2
    assert edges.index(first_half[0]) < edges.index(second_half[0])


def test_trajectory_navigation_previous():
    sampler = TrajectoryEdgeSampler(_linear_graph(), seed=0)
    first = sampler.current()
    sampler.next()
    sampler.previous()
    assert sampler.current() == first


def test_trajectory_at_start_initially():
    sampler = TrajectoryEdgeSampler(_linear_graph(), seed=0)
    assert sampler.at_start()


def test_trajectory_at_end_after_full_traversal():
    sampler = TrajectoryEdgeSampler(_linear_graph(), seed=0)
    for _ in range(sampler.total_count() - 1):
        sampler.next()
    assert sampler.at_end()


def test_trajectory_different_seeds_may_differ_on_division():
    # With a division, different seeds should (usually) produce different orders.
    s0 = TrajectoryEdgeSampler(_division_graph(), seed=0)
    s1 = TrajectoryEdgeSampler(_division_graph(), seed=42)
    # Both orderings are valid; we just check they cover the same edges
    assert set(tuple(e) for e in s0._edges) == set(tuple(e) for e in s1._edges)


# ---------------------------------------------------------------------------
# Skipping edges (all samplers)
# ---------------------------------------------------------------------------


def _chain_graph(n=5):
    g = nx.DiGraph()
    g.add_edges_from([(i, i + 1) for i in range(n)])
    for u, v in g.edges:
        g.edges[u, v]["score"] = float(u)
    return g


@pytest.fixture(params=["random", "trajectory", "ducb"])
def sampler(request):
    """Each sampler type over the same 5 edge chain."""
    g = _chain_graph()
    if request.param == "random":
        return RandomEdgeSampler(g, seed=0)
    if request.param == "trajectory":
        return TrajectoryEdgeSampler(g, seed=0)
    return DUCBEdgeSampler(g, {"score": True})


def _order(sampler):
    """Edges in sampling order, found without skipping anything."""
    edges = [sampler.current()]
    while (edge := sampler.next()) is not None:
        edges.append(edge)
    while sampler.previous() is not None:
        pass
    return edges


def test_skipped_edge_is_passed_over_going_forward(sampler):
    order = _order(sampler)
    sampler.next()
    sampler.skip_current()
    sampler.previous()

    assert sampler.current() == order[0]
    assert sampler.next() == order[2]


def test_skipped_edge_is_passed_over_going_back(sampler):
    order = _order(sampler)
    sampler.next()
    sampler.skip_current()
    sampler.next()

    assert sampler.current() == order[2]
    assert sampler.previous() == order[0]


def test_skipped_edges_keep_their_position(sampler):
    order = _order(sampler)
    sampler.next()
    sampler.skip_current()
    sampler.next()

    assert sampler.current_index() == 2
    assert sampler.total_count() == len(order)
    assert sampler.is_skipped(1)
    assert not sampler.is_skipped(0)


def test_at_start_ignores_skipped_edges_before_it(sampler):
    sampler.skip_current()
    sampler.next()

    assert sampler.current_index() == 1
    assert sampler.at_start()
    assert sampler.previous() is None
    assert sampler.current_index() == 1


def test_next_stays_put_if_every_remaining_edge_is_skipped(sampler):
    n = sampler.total_count()
    for _ in range(n - 1):
        sampler.next()
    sampler.previous()  # second to last
    sampler.next()  # last
    sampler.previous()
    last = sampler.current_index()
    assert last == n - 2
    # skip the last edge, then try to leave the second to last
    sampler.next()
    sampler.skip_current()
    sampler.previous()

    assert sampler.next() is None
    assert sampler.current_index() == n - 2


def test_skip_while_returns_first_edge_not_skipped(sampler):
    order = _order(sampler)
    should_skip = {order[0], order[1], order[3]}

    edge = sampler.skip_while(lambda e: e in should_skip)

    assert edge == order[2]
    assert sampler.current() == order[2]
    assert sampler.is_skipped(0) and sampler.is_skipped(1)
    assert not sampler.is_skipped(2)


def test_skip_while_does_nothing_when_nothing_is_skipped(sampler):
    first = sampler.current()

    assert sampler.skip_while(lambda e: False) == first
    assert sampler.current_index() == 0
    assert not sampler.is_skipped(0)


def test_skip_while_returns_none_when_everything_is_skipped(sampler):
    n = sampler.total_count()

    assert sampler.skip_while(lambda e: True) is None
    assert all(sampler.is_skipped(i) for i in range(n))
    # stays on the last edge
    assert sampler.current_index() == n - 1


def test_skip_while_is_usable_after_next(sampler):
    """The widget's loop: advance, then skip the edges that were edited."""
    order = _order(sampler)
    edited = {order[1], order[2]}

    sampler.next()
    edge = sampler.skip_while(lambda e: e in edited)

    assert edge == order[3]


# DUCB: the skipped edge's reward feeds the bandit

def test_ducb_skip_rewards_the_arm(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})

    sampler.skip_current()

    assert sampler._history[0][2] == 1.0
    assert sampler.discounted_arm_rewards["score"] == pytest.approx(1.0)


def test_ducb_skip_uses_the_given_reward(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})

    sampler.skip_current(reward=0.0)

    assert sampler._history[0][2] == 0.0
    assert sampler.discounted_arm_rewards["score"] == pytest.approx(0.0)


def test_ducb_skipped_edges_stay_visited(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    first = sampler.current()

    sampler.skip_current()
    seen = [first]
    while (edge := sampler.next()) is not None:
        seen.append(edge)

    # every edge is sampled once, the skipped one is not sampled again
    assert sorted(seen) == sorted(simple_graph.edges)


def test_ducb_skip_at_frontier_matches_a_recompute(two_arm_graph):
    sampler = DUCBEdgeSampler(two_arm_graph, {"score": True, "rank": True})
    first = sampler.current()
    assert sampler.skip_while(lambda e: e == first) != first
    sampler.provide_reward(0.0)
    played = dict(sampler.discounted_arm_played)
    rewards = dict(sampler.discounted_arm_rewards)

    sampler._recompute_bandit_state()

    for arm in played:
        assert sampler.discounted_arm_played[arm] == pytest.approx(played[arm])
        assert sampler.discounted_arm_rewards[arm] == pytest.approx(rewards[arm])


def test_ducb_replay_skips_edges_skipped_earlier(simple_graph):
    sampler = DUCBEdgeSampler(simple_graph, {"score": True})
    order = _order(sampler)
    sampler.next()
    sampler.skip_current()
    sampler.next()
    sampler.next()
    sampler.previous()
    sampler.previous()

    assert sampler.current() == order[0]
    assert sampler.next() == order[2]
