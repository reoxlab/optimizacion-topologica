"""Composición vertical a 30 cuadros por segundo con campos calculados."""
from PIL import Image,ImageDraw,ImageFont,ImageFilter,ImageChops
from functools import lru_cache
from pathlib import Path
import numpy as np
import json,sys,math
a=np.load('resultados/campos.npz')
data={k:a[k] for k in a.files}
m=json.loads(Path('resultados/cifras.json').read_text())
G='#CCA757'
W='#FFF9EE'
S='#BCC3CF'
R='#80001E'
red='#FF5876'
base=Image.new('RGB',(1080,1920),'#131315')
logo=Image.open('logo-reoxlab-v2.png').convert('RGB').crop((305,265,1295,1320)).resize((108,116))
base.paste(logo,(43,9))
@lru_cache(None)
def fuente(n,peso):
    """Devuelve Montserrat de tamaño n en píxeles y peso variable, o DejaVu si falta."""
    ruta=Path.home()/'.fonts/Montserrat-Variable.ttf'
    if not ruta.exists():
        return ImageFont.truetype('DejaVuSans.ttf',n)
    f=ImageFont.truetype(str(ruta),n)
    f.set_variation_by_axes([peso])
    return f

def texto(x,y,s,n,color=W,peso=650,ancla='lm',maximo=940,mono=False):
    """Dibuja s en (x,y) sin retorno. Ajusta tamaño n al ancho máximo según color, peso, ancla y fuente monoespaciada opcional."""
    while True:
        f=ImageFont.truetype('DejaVuSansMono.ttf',n) if mono else fuente(n,peso)
        if f.getlength(s)<=maximo:
            break
        n-=1
    d.text((x,y),s,font=f,fill=color,anchor=ancla)

d=ImageDraw.Draw(base)
texto(166,68,'REOX LAB',53,G,800)
texto(1010,69,'DISEÑO GENERATIVO    01 / 05',26,S,600,'rm')
d.rounded_rectangle((64,131,536,197),32,R)
texto(300,163,'Modelado con JAX-FEM',33,W,650,'mm')
d.line((560,164,1010,164),'#504331',2)
Y,X=np.mgrid[:451,:865]
metales={}
for k,col in [('mano',[191,208,224]),('opt',[244,193,93])]:
    luz=.79+.17*np.cos((X+Y*.65)/112)+.12*(1-Y/450)
    metales[k]=Image.fromarray(np.clip(luz[:,:,None]*col,0,255).astype('uint8'))
grid=Image.new('RGB',(865,451),'#1B1C21')
gd=ImageDraw.Draw(grid)
for i in range(0,865,45):
    gd.line((i,0,i,450),'#2E3037')
for i in range(0,451,45):
    gd.line((0,i,864,i),'#2E3037')

@lru_cache(80)
def pieza(k,paso):
    """Devuelve máscara de densidad para el paso SIMP o desplazamiento nodal amplificado según porcentaje de carga paso y diseño k."""
    if k=='historia':
        return Image.fromarray((255*data[k][paso,::-1]).astype('uint8')).resize(grid.size,Image.Resampling.BILINEAR)
    y,x=np.mgrid[:51,:97]
    puntos=np.stack((x*9,450-y*9),-1)+data['u'+k]*[4500,-4500]*.70*paso
    mask=Image.new('L',(865,551))
    draw=ImageDraw.Draw(mask)
    j,i=np.where(data[k])
    for poly in puntos[j[:,None]+[0,0,1,1],i[:,None]+[0,1,1,0]].round().astype(int).tolist():
        draw.polygon(sum(poly,[]),255)
    return mask

def panel(y,k,paso):
    """Pinta sin retorno el diseño k con origen vertical y, paso de iteración o porcentaje de carga. Ambos casos usan 9 px por celda."""
    x=111
    im.paste(grid,(x,y))
    mask=pieza(k,paso)
    alto=mask.height
    metal=metales['mano' if k=='mano' else 'opt'].resize((865,alto))
    if k!='historia':
        im.paste('#41434B',(x,y,x+865,y+alto),pieza(k,0))
    im.paste('#694527' if k!='mano' else '#475364',(x+4,y+8,x+869,y+alto+8),mask)
    im.paste(metal,(x,y),mask)
    filo=ImageChops.subtract(mask,ImageChops.offset(mask,2,3))
    im.paste('#FFF3CF',(x,y,x+865,y+alto),filo)
    for i in range(0,440,22):
        d.line((76,y+i+20,105,y+i),S,3)
    d.rectangle((103,y,111,y+451),fill=W)
    h=y+450
    if k!='historia':
        h-=round(data['u'+k][0,-1,1]*3150*paso)
    d.line((975,h-56-(paso*4/5 if k!='historia' else 80),975,h-34),red,10)
    d.polygon([(951,h-46),(999,h-46),(975,h-8)],red)
    d.ellipse((966,h-9,984,h+9),W)

def numero(v,n=3):
    """Devuelve el valor v redondeado a n decimales con coma."""
    return f'{v:.{n}f}'.replace('.',',')

def cuadro(i):
    """Devuelve el cuadro RGB de índice i desde cero. El ciclo de carga es ilustrativo y cuasiestático."""
    global im,d
    t=i/30
    im=base.copy()
    d=ImageDraw.Draw(im)
    carga=round(100-55*max(0,math.cos((t-3)*math.pi*.8))**2)
    if t>=42:
        d.rectangle((0,0,1080,1920),R)
        im.paste(logo.resize((200,215)),(440,490))
        texto(540,848,'¡Suscríbete!',123,G,800,'mm')
        texto(540,1000,'Ciencia y tecnología sin humo',54,W,600,'mm')
        texto(540,1190,'@reoxlab',75,G,750,'mm')
    elif t<20:
        if t<3:
            titulo,sub='¿Y si la pieza','se diseña sola?'
            paso=4+int(96*t/3)
            pie,nota='¿Cuánto gana en rigidez?','Se usa el mismo volumen de material.'
        elif t<10:
            titulo,sub='Diseño a mano','Una ménsula triangular'
            pie,nota=numero(m['mano']['flecha_mm'])+' mm','Flecha en la punta bajo 100 N'
        else:
            titulo,sub='¿Dónde conviene','dejar material?'
            paso=min(100,int((t-10)*10.5))
            pie,nota=f'Iteración {paso:03d}','Se conserva el 40 % del volumen disponible.'
        texto(68,320,titulo,90,W,780)
        texto(68,434,sub,86,G,720)
        if 3<=t<10:
            panel(635,'mano',carga)
            texto(70,1230,'Carga variable  ·  Deformación ×70',33,S)
        else:
            panel(635,'historia',paso)
            texto(70,1180,'DENSIDAD RELATIVA',26,S)
            for j in range(300):
                d.line((520+j,1173,520+j,1192),tuple(int(z+(b-z)*j/299) for z,b in zip((27,28,33),(244,193,93))))
            texto(480,1180,'0',30)
            texto(835,1180,'1',30)
        texto(68,1360,pie,89,G,780,maximo=875)
        texto(70,1470,nota,41,W,540,maximo=875)
    elif t<24:
        texto(65,325,'Optimización topológica',72)
        panel(490,'historia',100)
        texto(70,1065,'En cada iteración se calcula la deformación',38,S,550)
        texto(70,1120,'y se redistribuye el material.',38,S,550)
        d.rounded_rectangle((55,1210,1000,1490),22,'#26262C')
        codigo=Path('scripts/modelo.py').read_text().split('    historia = [rho]\n')[1].split('    mano =')[0].splitlines()
        for j,linea in enumerate(codigo):
            texto(78,1260+j*60,linea[4:],39,G if j in (0,2) else W,maximo=885,mono=True)
    elif t<36:
        texto(65,270,'¿Cuál se dobla menos?' if t<27 else 'Mismo volumen y carga',67)
        for y,k,s in [(397,'mano','A MANO'),(1040,'opt','OPTIMIZADA')]:
            texto(108,y-48,s,34,G if k=='opt' else S,750)
            panel(y,k,100 if t>=32 else carga)
            if t>=32 and k=='opt':
                texto(940,y-48,numero(m[k]['flecha_mm'],4)+' mm',39,W,700,'rm')
        texto(72,1570,'Misma escala  ·  Deformación ×70',33,S)
    else:
        texto(65,316,'Rigidez de la ménsula',73)
        panel(465,'opt',100)
        texto(64,1100,'+'+numero(m['aumento_pct'],1)+' %',138,G,820)
        texto(70,1245,'respecto al triángulo a mano',47)
        texto(70,1375,'Elasticidad lineal en 2D · Sin fabricación',37,S,550,maximo=870)
        texto(70,1450,'La ganancia depende de la fracción',39,W,550)
        texto(70,1510,'de volumen elegida.',39,W,550)
    return im

if __name__=='__main__':
    if len(sys.argv)>1:
        for i in (0,180,660,900,1170,1305):
            cuadro(i).resize((270,480)).save(f'/tmp/p{i}.png')
        cuadro(900).save('optimizacion-topologica-portada.png')
    else:
        for i in range(1350):
            sys.stdout.buffer.write(cuadro(i).tobytes())
