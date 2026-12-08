"""Finite nodal rotations with conjugate or spatial moment equilibrium."""

from math import pi

import numpy as np
import pytest
import xara
from opensees.errors import XaraError
from scipy.spatial.transform import Rotation


TRANSFORMS = ("Corotational02", "Corotational03")  # Rankin, Battini

# A nonzero commit and noncommuting trial rotations distinguish Incr from Init.
COMMIT = np.array([0.01, 0.05, -0.02, 0.21, -0.08, 0.12,
                   -0.02, 0.09, 0.07, -0.13, 0.18, 0.04])
STEP = np.array([0.01, -0.03, 0.02, -0.10, 0.14, 0.31,
                 0.05, -0.08, 0.04, 0.23, 0.12, -0.17])


def _analysis(m, transient=False):
    m.system("FullGeneral")  # The spatial tangent can be nonsymmetric.
    m.numberer("Plain")
    m.constraints("Plain")
    m.test("NormDispIncr", 1e-11, 80, 0)
    m.algorithm("Newton")
    if transient:
        m.integrator("Newmark", 0.5, 0.25)
        m.analysis("Transient")
    else:
        m.integrator("LoadControl", 1.0)
        m.analysis("Static")


def _beam(transform, rotation, **options):
    m = xara.Model(ndm=3, ndf=6, rotation=rotation, **options)
    m.node(1, (0., 0., 0.))
    m.node(2, (2., 0.4, -0.2))
    m.geomTransf(transform, 1, (0, 0, 1))
    m.element("elasticBeamColumn", 1, (1, 2), 1., 100., 40., 0.5, 0.35, 0.22, 1)
    _analysis(m)
    for i, u in enumerate(COMMIT.reshape(2, 6), 1):
        m.setNodeDisp(i, u.tolist(), "-commit")
    return m


def _force(m, step):
    for i, u in enumerate((COMMIT + step).reshape(2, 6), 1):
        m.setNodeDisp(i, u.tolist())
    assert m.analyze(1, operation="update") == 0
    return np.array(m.eleForce(1))


@pytest.mark.parametrize("rotation, moment", [
    ("incr", "init"), ("init", "incr"), ("iter", "incr"), ("incr", "invalid"),
])
def test_invalid_moment(rotation, moment):
    with pytest.raises(XaraError):
        xara.Model(ndm=3, ndf=6, rotation=rotation, moment=moment)


@pytest.mark.parametrize("rotation", ["incr", "init"])
def test_moment_transform(rotation):
    """Changing the test basis preserves orientation and maps m to T(theta)^T m."""
    def response(**options):
        m = _beam("Corotational03", rotation, **options)
        force = _force(m, STEP).reshape(2, 6)
        for i, (u, q) in enumerate(zip(COMMIT.reshape(2, 6), STEP.reshape(2, 6)), 1):
            if rotation == "incr":
                expected = Rotation.from_rotvec(q[3:]) * Rotation.from_rotvec(u[3:])
            else:
                expected = Rotation.from_rotvec(u[3:] + q[3:])
            # nodeRotation reports the committed orientation.
            m.setNodeDisp(i, (u + q).tolist(), "-commit")
            actual = Rotation.from_quat(m.nodeRotation(i))
            assert (actual * expected.inv()).magnitude() < 1e-12
        return force

    spatial = response(moment="spatial")
    np.testing.assert_allclose(response(moment="iter"), spatial, atol=1e-11)
    conjugate = spatial.copy()
    theta = STEP if rotation == "incr" else COMMIT + STEP
    for p, v in zip(conjugate, theta.reshape(2, 6)[:, 3:]):
        t = np.linalg.norm(v)
        cross = np.cross(v, p[3:])
        p[3:] += (-(1 - np.cos(t))/t**2 * cross
                  + (t - np.sin(t))/t**3 * np.cross(v, cross))

    for options in ({}, {"moment": rotation}, {"moment": "none"}):
        np.testing.assert_allclose(response(**options), conjugate, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("transform", TRANSFORMS)
@pytest.mark.parametrize("rotation", ["incr", "init"])
@pytest.mark.parametrize("spatial", [False, True], ids=["conjugate", "spatial"])
def test_tangent(transform, rotation, spatial):
    """Differentiate all 12 resisting forces at fixed committed state."""
    m = _beam(transform, rotation, moment="spatial" if spatial else rotation)
    h = 5e-5
    # At zero step T = I, but the derivative of T^T m can still be nonzero.
    for step in (np.zeros(12), STEP):
        _force(m, step)
        K = np.asarray(m.printA("-ret", "-k", 1.)).reshape(12, 12)
        D = np.column_stack([
            (_force(m, step + e) - _force(m, step - e))/(2*h)
            for e in h*np.eye(12)
        ])
        np.testing.assert_allclose(K, D, rtol=1e-7, atol=1e-7)
        if not spatial:
            np.testing.assert_allclose(K, K.T, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("transform", TRANSFORMS)
def test_reversal(transform):
    """Reverse the velocities of the bending and twisting cantilever at 0.25 s."""
    m = xara.Model(ndm=3, ndf=6, rotation="incr", moment="spatial")
    L, d, E = 0.6, 0.004, 200e9
    G, A, I = E/2.6, pi*d**2/4, pi*d**4/64
    H = 0.4 * 0.06**2  # 1 kg solid sphere
    tip = 9
    for i in range(1, tip + 1):
        m.node(i, (L*(i-1)/(tip-1), 0., 0.))
    m.fix(1, 1, 1, 1, 1, 1, 1)
    m.mass(tip, 1., 1., 1., H, H, H)
    m.geomTransf(transform, 1, (0, 0, 1))
    for i in range(1, tip):
        m.element("elasticBeamColumn", i, (i, i+1), A, E, G, 2*I, I, I, 1)

    v0 = np.array([0., 1.2, 0., 40., 0., 3.])
    for dof, v in enumerate(v0, 1):
        m.setNodeVel(tip, dof, float(v), "-commit")
    _analysis(m, transient=True)
    assert m.analyze(50, 0.005) == 0
    assert np.linalg.norm(m.nodeDisp(tip)[:3]) > 1e-3
    assert Rotation.from_quat(m.nodeRotation(tip)).magnitude() > 1e-2

    # Restart Newmark from reversed velocities, retaining positions and accelerations.
    m.wipeAnalysis()
    for i in range(2, tip + 1):
        for dof, v in enumerate(m.nodeVel(i), 1):
            m.setNodeVel(i, dof, -v, "-commit")
    _analysis(m, transient=True)
    assert m.analyze(50, 0.005) == 0
    assert m.getTime() == pytest.approx(0.5)
    for i in range(2, tip + 1):
        np.testing.assert_allclose(m.nodeDisp(i)[:3], 0., atol=1e-9)
        assert Rotation.from_quat(m.nodeRotation(i)).magnitude() < 1e-9
    np.testing.assert_allclose(m.nodeVel(tip), -v0, atol=1e-8, rtol=0.)


def _orbit(n):
    """One orbit and seven axial spins with exact motion Rz(a*t) Rx(b*t)."""
    m = xara.Model(ndm=3, ndf=6, moment="spatial", rotation="incr")
    a, b = 2*pi, 14*pi
    mass, H = 0.5, 0.4*0.5*0.05**2
    cosine, sine = {}, {}
    ends = {1: -0.25, 2: 0.25}
    for i, s in ends.items():
        m.node(i, (s, 0., 0.))
        m.mass(i, mass, mass, mass, H, H, H)
        for dof, v in [(2, s*a), (4, b), (6, a)]:
            m.setNodeVel(i, dof, v, "-commit")
        m.setNodeAccel(i, 1, -s*a*a, "-commit")
        m.setNodeAccel(i, 5, a*b, "-commit")
        # Force = mass*x'' and spatial couple = H*omega'.
        F, T = -mass*s*a*a, H*a*b
        cosine[i] = [F, 0., 0., 0., T, 0.]
        sine[i] = [0., F, 0., -T, 0., 0.]

    D, d, E = 0.020, 0.0195, 70e9
    A = pi*(D**2 - d**2)/4
    I = A*(D**2 + d**2)/16
    m.geomTransf("Corotational03", 1, (0, 0, 1))
    m.element("elasticBeamColumn", 1, (1, 2), A, E, E/2.66, 2*I, I, I, 1)
    m.timeSeries("Trig", 1, 0., 2., 1., "-shift", pi/2)
    m.timeSeries("Trig", 2, 0., 2., 1.)
    m.pattern("Plain", 1, 1, load=cosine)
    m.pattern("Plain", 2, 2, load=sine)
    _analysis(m, transient=True)

    for _ in range(4):
        assert m.analyze(n//4, 1./n) == 0
        phase = a*m.getTime()
        # Internal wrenches cancel about the origin at every converged state.
        balance = np.zeros(3)
        for i, s in ends.items():
            load = np.cos(phase)*np.array(cosine[i]) + np.sin(phase)*np.array(sine[i])
            x = np.array([s, 0., 0.]) + m.nodeDisp(i)[:3]
            acc = np.array(m.nodeAccel(i))
            balance += np.cross(x, mass*acc[:3] - load[:3]) + H*acc[3:] - load[3:]
        np.testing.assert_allclose(balance, 0., atol=1e-9)

    assert m.getTime() == pytest.approx(1.)
    return np.array([np.linalg.norm(m.nodeDisp(2)[:3]),
                     Rotation.from_quat(m.nodeRotation(2)).magnitude(),
                     np.linalg.norm(np.array(m.nodeVel(2)[3:]) - [b, 0., a])])


def test_spinning_orbit():
    """Position, orientation and angular velocity converge at second order."""
    coarse, fine = _orbit(160), _orbit(320)
    np.testing.assert_array_less(fine, [5e-4, 1.6e-2, 0.12])
    np.testing.assert_allclose(coarse / fine, 4., rtol=0.15)
