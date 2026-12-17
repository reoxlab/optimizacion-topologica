# Verificación local en Magi · v1.0.0

Se renderizó en la rama dev a partir del HEAD `f1716b93a68cd790ee8355b2e8db72ce869f9f29`. El commit de entrega que incorpora este informe y el MP4 se identifica con `git log -1 --format=%H -- INFORME.md`.

Se obtuvieron **4 passed** con `python3 -m pytest -q`. Se verificaron el volumen, la conexión del material con la carga, el equilibrio nodal por cuadratura independiente y la correspondencia de las mediciones con los desplazamientos. Graphify extrajo el código localmente.

| Comprobación | Resultado |
|---|---|
| MD5 del MP4 en Magi | `b475f422b7b5ef5c8be18d3c54018f65` |
| ffprobe, vídeo | H.264, 1080 × 1920, 30/1 fps, 1 350 cuadros, 45,000000 s |
| ffprobe, audio | AAC estéreo, 48 000 Hz, 45,000000 s |
| FFmpeg volumedetect | Media −15,8 dB, máximo −1,0 dB |
| Música propia CC0 1.0 | Variante ambiente, índice 1 por MD5 del nombre del proyecto |
| Portada | Composición del cuadro 900, 1080 × 1920 |
| Texto de X | 239 caracteres |

Se extrajeron y revisaron los PNG del MP4 en 0, 6, 22, 30, 39 y 43,5 s. Se comprobó la presencia del logotipo, la legibilidad del código de cuatro líneas, la escala común de las piezas y la tarjeta final. Los PNG de revisión se conservan localmente en frames/.

## Cifras y alcance

Con 100 N y el 40 % del volumen se obtuvieron flechas de 0,241 mm y 0,0219 mm, respectivamente, para la referencia y la pieza optimizada. Se calculó el aumento del 1 000,9 % con los valores sin redondear. Se muestran 100 iteraciones y una ampliación de la deformación de 70 veces.

El primer mallado del triángulo dejó la esquina cargada fuera del sólido. Se descartó ese cálculo y se trasladó una celda de la base a la punta. Se activó doble precisión tras detectar un residuo de equilibrio en precisión simple. La punta queda muy flexible, por lo que el porcentaje solo corresponde a esta referencia y esta malla. No se verificó convergencia espacial ni se ensayó una pieza fabricada.

Se usaron los elementos y la integración de JAX-FEM en CPU con ensamblaje en NumPy y solución dispersa en SciPy. Se prepararon seis textos según la petición que amplía las cinco redes del SPEC. Quedan sujetos a revisión de Francisco. No se programó ni publicó contenido.

No hay remoto configurado. Se omitieron la comparación con origin/dev y la comprobación del MD5 en otra máquina por tratarse de una entrega local en Magi sin transferencia ni push.
