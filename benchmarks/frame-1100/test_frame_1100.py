import numpy as np
import pytest
import xara


# Tip (ux, uy, uz, vy) at t=5 with the original zero initial acceleration
# and Rayleigh damping based on the undeformed stiffness.
TIP_RESPONSE = {
    "PDelta": (0.0, 1.834838290, 2.202988676, -0.131317349),
    "Corotational01": (-0.404721953, 1.628956616, 1.999453639, -0.204059939),
    "Corotational02": (-0.403603820, 1.626392774, 1.996973801, -0.206565681),
    "Corotational03": (-0.404648195, 1.628646873, 1.999360661, -0.204417875),
}
TRANSFORMS = [
    "Linear",
    "PDelta",
    # "Corotational",
    "Corotational01",
    "Corotational02", 
    "Corotational03", 
    "Corotational04", 
    "Corotational05"
]


def _cantilever(transform):
    m = xara.Model(ndm=3, ndf=6)
    ne = 8
    L = 10.0
    tip = ne + 1

    for n in range(1, tip + 1):
        m.node(n, ((n - 1)*L/ne, 0.0, 0.0))

    m.fix(1, 1, 1, 1, 1, 1, 1)
    m.geomTransf(transform, 1, (0, 0, 1))

    for e in range(1, tip):
        m.element("elasticBeamColumn", e, (e, e+1), 1.0, 1.0e4, 4.0e3,
                  1.5e-2, 1.0e-2, 2.0e-2, 1, "-mass", 0.5)

    m.timeSeries("Constant", 1)
    m.pattern("Plain", 1, 1, load={tip: [0.0, 0.6, 0.4, 0.0, 0.0, 0.0]})
    m.rayleigh(0.05, 0.0, 0.002, 0.0)

    m.system("FullGeneral")
    m.numberer("Plain")
    m.constraints("Plain")
    m.test("NormDispIncr", 1e-10, 60, 0)
    m.algorithm("Newton")
    m.integrator("Newmark", 0.5, 0.25)
    m.analysis("Transient")
    return m, tip


@pytest.mark.parametrize("transform", list(TIP_RESPONSE))
def test_analysis(transform):
    m, tip = _cantilever(transform)
    assert m.analyze(100, 0.05) == 0
    assert m.getTime() == pytest.approx(5.0)
    disp, vel = m.nodeDisp(tip), m.nodeVel(tip)
    print(disp, vel)
    assert (*disp[:3], vel[1]) == pytest.approx(TIP_RESPONSE[transform], abs=1e-6)


@pytest.mark.parametrize("transform", TRANSFORMS)
def test_initial_stiffness(transform):
    """K0 must stay fixed while the loaded cantilever deforms."""
    m, tip = _cantilever(transform)
    k0 = np.asarray(m.printA("-ret", "-ki", 1.0))
    norm = np.linalg.norm(k0)
    assert norm > 0.0

    previous = 0
    for step in (1, 25, 50, 75, 100):
        assert m.analyze(step - previous, 0.05) == 0
        previous = step
        ki = np.asarray(m.printA("-ret", "-ki", 1.0))
        drift = np.linalg.norm(ki - k0) / norm
        assert drift < 1e-12, f"Relative K0 drift at t={m.getTime()}: {drift}"
    assert m.nodeDisp(tip, 2) > 0.0


@pytest.mark.parametrize("transform", TRANSFORMS)
def test_initial_tangent(transform):
    """A constant K0 must also equal the unloaded tangent."""
    m, _ = _cantilever(transform)
    k0 = m.printA("-ret", "-ki", 1.0)
    tangent = m.printA("-ret", "-k", 1.0)
    np.testing.assert_allclose(k0, tangent, rtol=1e-12, atol=1e-10)


if __name__ == "__main__":
    test_analysis("Corotational03")
