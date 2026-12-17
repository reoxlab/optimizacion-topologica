# SPEC — optimizacion-topologica (vídeo Reox Lab)

Serie «Diseño generativo» 1/5. Aprobado por Francisco el 2026-12-14 19:19
(«sí lo quiero hacer, y no solo un vídeo, varios»). Publicación: lunes
12 de abril de 2027, 19:00 CST, 5 redes. FB/YT se programan el lunes
15 de marzo de 2027 19:00; X el 15 de marzo 19:15. TikTok en tanda posterior.

## Idea

Una ménsula que sostiene una carga: primero el diseño dibujado a mano,
después el algoritmo de optimización topológica (JAX-FEM) redistribuye el
mismo volumen de material y la pieza «crece» sola. Se mide la rigidez de
ambas con el mismo volumen. Prohibido copiar el 60 % del reel fuente
(rawmechatronics, Dg6h8eAtdQR); publicar solo cifras medidas en el repo.

## Modelo

- JAX-FEM en Magi (clon /home/rixuko/jax-fem, env conda jax-fem, CPU).
  Base: ejemplo de optimización topológica de JAX-FEM, adaptado.
- Dominio 2D: ménsula empotrada a la izquierda, carga vertical en la
  esquina libre. Fracción de volumen fija (p. ej. 0,40) idéntica para el
  diseño a mano y el optimizado.
- Diseño a mano: ménsula triangular maciza de igual volumen.
- Métrica: energía de deformación / flecha en el punto de carga; rigidez
  = carga / flecha. Comparación en porcentaje, medida.
- Declarar en pantalla y README: elasticidad lineal, 2D, sin fabricación;
  el resultado depende de la fracción de volumen elegida.

## Vídeo (esqueleto maestro §2.3)

- 45,0 s, 1080×1920, 30 fps, español, unidades SI, audio CC0 propio.
- Logo v2 en cabecera; pastilla «Modelado con JAX-FEM».
- 0–3 s: la pieza creciendo en movimiento + «¿Y si la pieza se diseña sola?»
- 3–10 s: diseño a mano bajo carga, flecha medida.
- 10–20 s: el algoritmo redistribuye el material, iteraciones visibles.
- 20–24 s: fragmento de código clave (bucle de optimización, 1–6 líneas).
- 24–36 s: contraste a mano vs optimizada, misma escala, mismo volumen.
- 36–42 s: veredicto con la cifra medida.
- 42–45 s: tarjeta de suscripción.
- Sin leyenda de crédito al autor; la fuente queda solo en este SPEC/README.

## Verificación

Tests en verde, HEAD = origin/dev, árbol limpio, MD5 máquina↔VM idéntico,
fotogramas leídos, cifras reproducibles desde el repo. Repos Gitea
fpena/optimizacion-topologica + GitHub reoxlab/optimizacion-topologica
cuando llegue su turno, cada uno con su sí tras su aviso de riesgo.
Crons solo tras verificar y con textos aprobados por Francisco.
