
import xara

def test_no_section():
    m = xara.Model(ndm=3,ndf=6)

    m.node(1, (0, 0, 0))
    m.node(2, (1, 0, 0))
    m.node(3, (1, 1, 0))
    m.node(4, (0, 1, 0))

    try:
        m.element("ShellMITC4", 1, (1,2,3,4))
        assert False
    except:
        assert True


