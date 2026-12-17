# Optimización topológica · Reox Lab v1.0.0

Se compara la rigidez vertical de dos ménsulas con el mismo volumen de material. Se empotra el borde izquierdo de un dominio de 192 mm de largo por 100 mm de alto y 5 mm de espesor. En la esquina inferior derecha se aplican 100 N hacia abajo. Se considera elasticidad lineal en dos dimensiones, tensión plana, módulo de Young de 70 GPa y coeficiente de Poisson de 0,30.

## Modelo y medición

Se adaptó el ejemplo de minimización de la flexibilidad de JAX-FEM en `docs/source/learn/topology_optimization/example.ipynb`. Se usó el clon de Magi en la revisión `01d11bdb57aa76dcfe7189e0e77d067960c2a6ac`. Con FiniteElement de JAX-FEM se obtuvieron los gradientes físicos y pesos de integración de cuatro puntos por cuadrilátero bilineal. Se ensambló la matriz de rigidez con NumPy y se resolvió el sistema disperso con SciPy en doble precisión.

Se dividió el dominio en 96 × 50 celdas de 2 mm de lado. Para el diseño a mano se seleccionaron los centros contenidos en un triángulo rectángulo de 80 mm de altura. La última celda quedó fuera del triángulo por el criterio de selección. Se trasladó la celda superior izquierda a la punta para aplicar la fuerza directamente al material y conservar las 1 920 celdas, equivalentes a 38,4 cm³.

Se partió de una densidad relativa uniforme de 0,40. Se interpoló la rigidez con el método de material sólido isotrópico con penalización (SIMP), exponente 3 y rigidez residual de 10⁻⁸ respecto al sólido. Se filtró la sensibilidad con radio de 2,2 celdas. En cada actualización por criterios de optimalidad se ajustó el multiplicador por bisección, con un cambio máximo de 0,15 por celda y densidad mínima de 0,001.

Después de 100 iteraciones se conservaron las 1 920 celdas de mayor densidad y se resolvieron de nuevo ambas geometrías binarias. Se dividió la fuerza entre la magnitud del desplazamiento vertical de la esquina cargada para obtener la rigidez. En la Tabla 1 se comparan las mediciones de `resultados/cifras.json`.

**Tabla 1. Respuesta elástica bajo 100 N.**

| Diseño | Flecha (mm) | Rigidez (N/m) | Energía de deformación (J) |
|---|---:|---:|---:|
| A mano | 0,240954 | 415 018 | 0,012048 |
| Optimizado | 0,021887 | 4 568 868 | 0,001094 |

De la Tabla 1 se obtiene una rigidez 11,009 veces la de referencia, es decir, un aumento del 1 000,9 %. En el triángulo la carga se transmite por una punta de una celda de espesor en el plano, mientras que en el diseño optimizado se forman diagonales y un cordón inferior. La comparación es sensible a la discretización de la punta, la carga puntual y la fracción de volumen elegida.

Se verificaron la conectividad por caras y el equilibrio mediante una segunda integración de las fuerzas internas independiente de JAX-FEM. Quedan pendientes la convergencia al refinar la malla y la validación experimental. No se consideraron plasticidad, pandeo ni restricciones de fabricación. La deformación se amplificó 70 veces para visualizarla. Se escaló la solución lineal al variar la carga, sin calcular una respuesta dinámica. El color durante las iteraciones indica densidad relativa.

## Reproducción en Magi

Desde la raíz del repositorio se ejecutan los siguientes comandos con el entorno local de JAX-FEM y Python del sistema con NumPy, SciPy, Pillow y pytest.

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 PYTHONPATH=$HOME/jax-fem ~/conda-envs/jax-fem/bin/python scripts/modelo.py
python3 -m pytest -q
bash scripts/render.sh
```

Se requieren FFmpeg con libx264 y AAC, Montserrat en `~/.fonts/Montserrat-Variable.ttf` o DejaVu Sans, y el tema propio `~/musica-reoxlab/reoxlab-tema-ambiente-45s-norm.wav`. El archivo `resultados/campos.npz` contiene las densidades, las dos máscaras binarias y los desplazamientos nodales en metros. Para repetir únicamente el montaje basta ejecutar el último comando.
