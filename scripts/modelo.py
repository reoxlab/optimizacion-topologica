"""Ménsula en tensión plana. Longitudes en metros y fuerzas en newtons."""
import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.ndimage import convolve
from jax_fem.fe import FiniteElement
from jax_fem.generate_mesh import Mesh
import jax
jax.config.update("jax_enable_x64", True)

nx, ny = 96, 50
y, x = np.mgrid[:ny+1, :nx+1]
p = np.column_stack((x.ravel(), y.ravel()))*.002
c = np.arange(len(p)).reshape(x.shape)[:-1,:-1].reshape(-1,1)+[0,1,nx+2,nx+1]
fe = FiniteElement(Mesh(p,c,'QUAD4'),2,2,'QUAD4')
g,w = fe.get_shape_grads()
B = np.zeros((*w.shape,3,8))
B[:,:,0,::2] = B[:,:,2,1::2] = g[:,:,:,0]
B[:,:,1,1::2] = B[:,:,2,::2] = g[:,:,:,1]
D = 70e9/.91*np.array([[1,.3,0],[.3,1,0],[0,0,.35]])
K = np.einsum('eqji,jk,eqkl,eq->eil',B,D,B,w*.005,optimize=True)
d = (2*c[:,:,None]+[0,1]).reshape(-1,8)
ij = tuple(a.ravel() for a in np.broadcast_arrays(d[:,:,None],d[:,None,:]))
libre = np.repeat(p[:,0]>0,2)
F = np.zeros(len(p)*2)
F[2*nx+1] = -100
Y,X = np.mgrid[-2:3,-2:3]
H = np.maximum(0,2.2-np.hypot(X,Y))

def resolver(rho):
    """Recibe densidades por celda y devuelve desplazamientos en m y beneficio marginal SIMP. Se fija el borde izquierdo."""
    A = coo_matrix(((K*(1e-8+(1-1e-8)*rho.ravel()[:,None,None]**3)).ravel(),ij),shape=(len(F),)*2).tocsc()
    u = np.zeros_like(F)
    u[libre] = spsolve(A[libre][:,libre],F[libre])
    return u, 3*(1-1e-8)*rho**2*np.einsum('ei,eij,ej->e',u[d],K,u[d]).reshape(rho.shape)

def actualizar(rho, beneficio):
    """Filtra el beneficio local y devuelve densidades con media 0,40 por bisección y cambio máximo de 0,15."""
    b = convolve(rho*beneficio,H,mode='constant')/convolve(np.ones_like(rho),H,mode='constant')/rho
    lo,hi = 0.,b.max()*10
    for _ in range(65):
        m = (lo+hi)/2
        nueva = np.clip(rho*np.sqrt(b/m),np.maximum(.001,rho-.15),np.minimum(1,rho+.15))
        if nueva.mean()>.4:
            lo=m
        else:
            hi=m
    return nueva

if __name__=='__main__':
    rho = np.full((ny,nx),.4)
    historia = [rho]
    for paso in range(100):
        u, beneficio = resolver(rho)
        rho = actualizar(rho, beneficio)
        historia.append(rho)
    mano = (np.arange(ny)[:,None]+.5 < 40*(1-(np.arange(nx)+.5)/nx)).astype(float)
    # Se traslada una celda de la base a la punta para que la carga toque el sólido.
    mano[39,0]=0
    mano[0,-1]=1
    opt = np.zeros_like(rho)
    opt.flat[np.argsort(rho.ravel())[-1920:]]=1
    assert mano.sum()==opt.sum()
    datos={}
    campos={}
    for nombre,r in [('mano',mano),('opt',opt)]:
        u,_=resolver(r)
        f=-u[2*nx+1]
        datos[nombre]=dict(celdas=int(r.sum()),flecha_mm=f*1000,rigidez_N_m=100/f,energia_J=50*f)
        campos[nombre]=r
        campos['u'+nombre]=u.reshape(ny+1,nx+1,2)
    datos['aumento_pct']=100*(datos['opt']['rigidez_N_m']/datos['mano']['rigidez_N_m']-1)
    np.savez_compressed('resultados/campos.npz',historia=np.array(historia,dtype='f'),**campos)
    with open('resultados/cifras.json','w') as salida:
        json.dump(datos,salida,indent=2)
    print(datos)
