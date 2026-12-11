"""
https://github.com/peer-open-source/xara/issues/156

Two columns of height 1 share a free node 2 (top); both bases fixed. 
Column B has a moment release (about local z)
at its base (end i). A lateral load P = 1 acts at node 2 along global Y (bending about local z for vecxz = (1,0,0)).
The tops are tied in translation (equalDOF), their rotations are free, so the release changes the lateral stiffness.
"""
import pytest


E, G, A, I, J = 1.0, 1.0, 1.0, 1.0, 1.0


def construir(ops, liberar: bool):
    ops.node(1, 0.0, 0.0, 0.0)
    ops.node(3, 1.0, 0.0, 0.0)
    ops.node(2, 0.0, 0.0, 1.0)
    ops.node(4, 1.0, 0.0, 1.0)
    ops.fix(1, 1, 1, 1, 1, 1, 1)
    ops.fix(3, 1, 1, 1, 1, 1, 1)
    ops.equalDOF(2, 4, 1, 2, 3)  # rigid link in translation between the two tops
    ops.geomTransf("Linear", 1, 1.0, 0.0, 0.0)
    ops.element("elasticBeamColumn", 1, 1, 2, A, E, G, J, I, I, 1)

    extra = ["-releasez", 1] if liberar else []  # 1 = release at end i
    ops.element("elasticBeamColumn", 2, 3, 4, A, E, G, J, I, I, 1, *extra)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-12, 10)
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    ops.analyze(1)
    return ops.nodeDisp(2, 2)

def test_release():
    for liberar, value in ((False, 0.16666666666667), (True, 0.33333333333333)):
        import xara
        ops = xara.Model(ndm=3, ndf=6)
        assert construir(ops, liberar) == pytest.approx(value, 1e-12)


if __name__ == "__main__":
    test_release()
