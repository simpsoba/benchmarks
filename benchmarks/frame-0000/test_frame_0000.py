import xara
import pytest

@pytest.mark.parametrize(
    'element', ['ForceFrame', 'forceBeamColumn']
)
@pytest.mark.parametrize(
    'syntax', [
        'keyword', 'a-inline', 'a-inline_split', 
        'b-predefined', 
        'c-prismatic', 
        'd-sections', 
        pytest.param('d-sections_list', 
                    marks=pytest.mark.skip(reason='Documented section-list syntax is not implemented by the frame parser'))
    ]
)
def test_constructors(syntax, element):
    # A, Iz, Iy, J, E, G, L, m = 216, 2592, 5832, 6085.1201362, 3600, 1500, 96.0, 4.968e-05

    # From SAP2000 1-0014a
    A  = 216
    Iz = 2592
    Iy = 5832
    J = 6085.1201362
    E = 3600
    G = 1500
    L = 96.0
    m = 4.968e-05

    model = xara.Model(ndm=3, ndf=6)
    model.node(1, 0, 0, 0)
    model.node(2, L, 0, 0)
    model.fix(1, 1, 1, 1, 1, 1, 1)
    model.fix(2, 1, 0, 0, 1, 0, 0)

    T = 1
    S = 3
    I = 4 # for beamIntegration
    if element == 'forceBeamColumn': # TODO: want to use ElasticFrame with forceBeamColumn
        model.section('Elastic', S, E=E, A=A, Iz=Iz, Iy=Iy, G=G, J=J) #, Ay=A, Az=A)
    else:
        model.section('ElasticFrame', S, E=E, A=A, Iz=Iz, Iy=Iy, G=G, J=J, Ay=A, Az=A)
    model.geomTransf('Linear', T, (0, 0, 1))

    # element = 'ForceFrame' # 'forceBeamColumn' # 
    if syntax == 'keyword':
        # element = 'ForceFrame'
        model.element(element, 1, (1, 2), section=S, transform=T, shear=0, mass=m, n=8, gauss_type='Legendre')
    elif syntax == 'a-inline':
        model.element(element, 1, (1, 2), T, ['Legendre', S, 8], '-mass', m, '-shear', 0)
    elif syntax == 'a-inline_split':
        model.element(element, 1, (1, 2), T, 'Legendre', S, 8, '-mass', m, '-shear', 0)
    elif syntax == 'b-predefined':
        model.beamIntegration('Legendre', I, S, 8)
        model.element(element, 1, (1, 2), T, I, '-mass', m, '-shear', 0)
    elif syntax == 'c-prismatic':
        model.element(element, 1, (1, 2), 8, S, T, '-mass', m, '-shear', 0, '-integration', 'Lobatto')
    elif syntax == 'd-sections':
        model.element(element, 1, (1, 2), 8, '-sections', *([S] * 8), T, '-mass', m, '-shear', 0, '-integration', 'Legendre')
    elif syntax == 'd-sections_list':
        model.element(element, 1, (1, 2), T, '-sections', [S] * 8, '-mass', m, '-shear', 0, '-integration', 'Legendre')

    model.constraints('Transformation')
    model.system('BandGeneral')

    ev = model.eigen(2, solver='-genBandArpack')
    assert len(ev) == 2
    assert ev[0] == pytest.approx(13268.512, rel=1e-6)
    assert ev[1] == pytest.approx(29854.153, rel=1e-6)

@pytest.mark.parametrize("element", [
    "PrismFrame", "ForceFrame", "ExactFrame", "forceBeamColumn"
])
def test_transform(element):
    # Set up the model
    model = xara.Model(ndm=3, ndf=6)

    model.node(1, 0, 0, 0)
    model.node(2, 0, 5, 0)
    model.node(3, 0, 5, 5)

    fixed = 6 * [1]
    model.fix(1, *fixed)

    # Define geometry transforms
    model.geomTransf("Linear", 1, (-1, 0, 0))

    # Invalid vecxz
    model.geomTransf("Linear", 2, ( 0, 0, 1))

    # Some reasonable properties (~300x600mm RC)
    A, E, G, J, Iz, Iy = 0.18, 30e9, 12e9, 0.01, 0.005, 0.005

    model.section("ElasticFrame", 1, E=E, A=A, Iz=Iz, Iy=Iy, G=G, J=J)
    # define elements

    model.element(element, 1, (1, 2), section=1, transform=1)
    try:
        model.element(element, 2, (2, 3), section=1, transform=2)
    except:
        assert True
        model.wipe()
        return 
    
    raise Exception("Expected error not raised")


@pytest.mark.parametrize("element", [
    "PrismFrame", "ForceFrame", "ExactFrame", "forceBeamColumn"
])
def test_transform_missing(element):
    # Set up the model
    model = xara.Model(ndm=3, ndf=6)

    model.node(1, 0, 0, 0)
    model.node(2, 0, 5, 0)
    model.node(3, 0, 5, 5)

    fixed = 6 * [1]
    model.fix(1, *fixed)


    # Reasonable properties
    A, E, G, J, Iz, Iy = 0.18, 30e9, 12e9, 0.01, 0.005, 0.005

    model.section("ElasticFrame", 1, E=E, A=A, Iz=Iz, Iy=Iy, G=G, J=J)
    # define elements
    try:
        model.element(element, 2, (2, 3), section=1, transform=1)
    except:
        assert True
        model.wipe()
        return 
    
    raise Exception("Expected error not raised")


@pytest.mark.parametrize("transform", ["Linear", "Corotational", "PDelta"])
def test_transform_clobber(transform):
    # Set up the model
    model = xara.Model(ndm=3, ndf=6)

    # Define geometry transforms
    model.geomTransf("Linear", 1, (-1, 0, 0))
    try:
        model.geomTransf(transform, 1, ( 0, 0, 1))
    except:
        assert True
        model.wipe()
        return

    assert False, "Expected error not raised"


@pytest.mark.parametrize("ele_type", ["PrismFrame", "forceBeamColumn", "ForceFrame"])
def test_no_section(ele_type):
    """
    Ensure graceful handling of invalid section tag
    """
    # Set up the model
    model = xara.Model(ndm=3, ndf=6)

    model.node(1, 0, 0, 0)
    model.node(2, 0, 5, 0)
    model.node(3, 0, 5, 5)

    fixed = 6 * [1]
    model.fix(1, *fixed)

    # Define geometry transforms
    model.geomTransf("Linear", 1, (-1, 0, 0))

    # Some reasonable properties
    A, E, G, J, Iz, Iy = 0.18, 30e9, 12e9, 0.01, 0.005, 0.005

    model.section("ElasticFrame", 1, E=E, A=A, Iz=Iz, Iy=Iy, G=G, J=J)


    try:
        model.element(ele_type, 1, (1, 2), section=2, transform=1)
    except:
        assert True
        model.wipe()
        return

    assert False, "Expected error not raised"




def test_clobber_section():
    """
    Ensure graceful handling of invalid geometric transformation vectors 
    in 3D frame elements.
    This segfaults upstream.
    """
    # Set up the model
    model = xara.Model(ndm=3, ndf=6)

    # Some reasonable properties (~300x600mm RC)
    A, E, G, J, Iz, Iy = 0.18, 30e9, 12e9, 0.01, 0.005, 0.005

    model.section("ElasticFrame", 1, E=E, A=A, Iz=Iz, Iy=Iy, G=G, J=J)
    try:
        model.section("ElasticFrame", 1, E=E, A=A, Iz=Iz, Iy=Iy, G=G, J=J)
    except:
        assert True
        model.wipe()
        return

    assert False, "Expected error not raised"

