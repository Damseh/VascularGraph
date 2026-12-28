import numpy as np
import pytest

import vascgraph


@pytest.fixture(scope="session")
def tree():
    """A small vessel map and its true graph."""
    return vascgraph.synthetic_vessels()


@pytest.fixture(scope="session")
def graph(tree):
    return vascgraph.extract(tree[0])


@pytest.fixture(scope="session")
def two_trees(tree):
    """A vessel map with the tree and a short separate vessel, and its graph."""
    data = np.pad(tree[0].astype("u1"), ((0, 0), (0, 0), (0, 24)))
    data[20:60, 44:51, 106:113] = 1
    volume = vascgraph.Volume(data, (1, 1, 1), "um", "two.nii.gz")
    return volume, vascgraph.extract(volume)


def tube(radius, size=48, direction=(1, 0.3, 0.2), axis_order="zyx"):
    """A straight tube through the middle of a cube. Its axis is given as x, y, z."""
    d = np.array(direction, float)
    d /= np.linalg.norm(d)
    x = np.stack(np.meshgrid(*[np.arange(size)] * 3, indexing="ij"), -1) - (size - 1) / 2
    t = x @ d
    v = (np.linalg.norm(x - t[..., None] * d, axis=-1) < radius) & (abs(t) < 0.42 * size)
    return v.transpose(2, 1, 0)


@pytest.fixture
def make_tube():
    return tube
