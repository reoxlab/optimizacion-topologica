"""Verificación independiente de volumen, conectividad, trabajo y equilibrio."""
import json
import numpy as np
from scipy.ndimage import label
from pathlib import Path
ruta=Path(__file__).parents[1]/'resultados'
a=np.load(ruta/'campos.npz')
m=json.loads((ruta/'cifras.json').read_text())

def test_volumen():
    """Sin argumentos ni retorno. Comprueba la restricción en todos los pasos y al discretizar."""
    np.testing.assert_allclose(a['historia'].mean((1,2)),.4,atol=1e-6)
    assert a['mano'].sum()==a['opt'].sum()==1920

def test_union():
    """Sin argumentos ni retorno. Exige unión por caras hasta la esquina cargada."""
    for k in ('mano','opt'):
        assert label(a[k])[1]==1 and a[k][0,-1] and a[k][:,0].any()

def test_equilibrio():
    """Sin argumentos ni retorno. Reintegra las fuerzas internas mediante cuadratura manual de Gauss en SI."""
    for k in ('mano','opt'):
        u=a['u'+k]
        assert not u[:,0].any()
        nodos=np.stack([u[:-1,:-1],u[:-1,1:],u[1:,1:],u[1:,:-1]],axis=2)
        R=np.zeros_like(u)
        s=np.array([-1,1,1,-1])
        t=np.array([-1,-1,1,1])
        for x,y in zip(s/np.sqrt(3),t/np.sqrt(3)):
            G=np.stack([s*(1+t*y),t*(1+s*x)],axis=1)/.004
            grad=nodos.swapaxes(-1,-2)@G
            e=(grad+grad.swapaxes(-1,-2))/2
            sigma=70e9/1.3*(e+.3/.7*np.trace(e,axis1=-2,axis2=-1)[...,None,None]*np.eye(2))
            local=(G@sigma)*5e-9*(1e-8+(1-1e-8)*a[k])[...,None,None]
            for i,(j,l) in enumerate([(0,0),(0,1),(1,1),(1,0)]):
                R[j:j+50,l:l+96]+=local[:,:,i]
        R[0,-1,1]+=100
        assert abs(R[:,1:]).max()<1e-6
        np.testing.assert_allclose(R[:,0].sum(0),[0,100],atol=1e-6)

def test_medicion():
    """Sin argumentos ni retorno. Contrasta las cifras publicadas con el desplazamiento nodal."""
    for k in ('mano','opt'):
        f=-a['u'+k][0,-1,1]
        assert f>0 and np.isclose(f*1000,m[k]['flecha_mm'])
        assert np.isclose(100/f,m[k]['rigidez_N_m']) and np.isclose(50*f,m[k]['energia_J'])
    assert np.isclose(m['aumento_pct'],100*(m['mano']['flecha_mm']/m['opt']['flecha_mm']-1))
