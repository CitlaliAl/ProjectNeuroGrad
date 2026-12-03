# NeuroGrad: Optimización del Aprendizaje de una Neurona Artificial mediante el Descenso del Gradiente

Proyecto Final de **Cálculo Vectorial** — Ingeniería en Tecnologías de la Información e Innovación Digital (4.º Cuatrimestre, Universidad Politécnica de Chiapas).

- **Caso de Estudio:** Opción A — Entrenamiento de una Neurona Artificial (*Machine Learning*).
- **Docente:** Dr. Alonso Guadalupe Hernández Mendoza.
- **Integrantes del Equipo:**
  - Integrante 1: Citlali Montserrat Alvarado Pérez
  - Integrante 2: Manuel de Jesús Herrera Mérida
  - Integrante 3: Joseph Emiliano Ovando de los Santos
  - Integrante 4: Jonathan Rodriguez Cabrera 

---

## 1. Descripción del Problema y Modelo Matemático

Modelamos una **neurona artificial lineal** que predice la **latencia de respuesta de un servidor ($y$, en centenas de ms)** en función de su **carga normalizada ($x \in [0.10, 1.00]$)**:

$$\hat{y}(x) = w x + b$$

donde $w$ es el **peso** (pendiente) y $b$ es el **sesgo** (intercepto). A partir de $N = 40$ datos sintéticos con ruido generados alrededor de la relación real $y = 3.0x + 1.5 + \varepsilon$, definimos la **función de pérdida (Error Cuadrático Medio, MSE)**:

$$L(w, b) = \frac{1}{N} \sum_{i=1}^{N} (w x_i + b - y_i)^2$$

El objetivo del entrenamiento es encontrar los parámetros óptimos $(w^*, b^*)$ que **minimizan** $L(w, b)$ implementando desde cero (sin diferenciación automática ni optimizadores externos):

1. **Derivadas parciales por diferencias finitas centradas:**
   $$\frac{\partial L}{\partial w} \approx \frac{L(w+h, b) - L(w-h, b)}{2h}, \qquad \frac{\partial L}{\partial b} \approx \frac{L(w, b+h) - L(w, b-h)}{2h}$$
2. **Vector gradiente:** $\nabla L(w, b) = \left(\frac{\partial L}{\partial w}, \frac{\partial L}{\partial b}\right)$.
3. **Derivada direccional:** Para cualquier vector $\mathbf{v} \neq \mathbf{0}$, se normaliza $\mathbf{u} = \frac{\mathbf{v}}{\|\mathbf{v}\|}$ y se calcula $D_{\mathbf{u}}L = \nabla L \cdot \mathbf{u}$.
4. **Teorema fundamental:** Se verifica computacionalmente con 1,000 direcciones aleatorias que $-\|\nabla L\| \le D_{\mathbf{u}}L \le \|\nabla L\|$.
5. **Descenso del Gradiente:** Se actualizan iterativamente los pesos siguiendo la dirección de máximo descenso ($-\nabla L$):
   $$P_{k+1} = P_k - \alpha \nabla L(P_k)$$
   hasta cumplir $\|\nabla L(P_k)\| < \text{tol}$ o alcanzar el máximo de iteraciones.

---

## 2. Estructura del Proyecto

```text
NeuroGrad/
├── main.py                # Orquestador principal, parámetros configurables y modo en vivo
├── calculo_vectorial.py   # Módulo matemático puro (diferencias finitas, ∇L, D_u L, GD)
├── graficas.py            # Módulo de visualización (exporta PNG y PDF a 300 dpi)
├── requirements.txt       # Dependencias permitidas (numpy y matplotlib)
├── README.md              # Documentación, flujo y guía de defensa técnica
└── figuras/               # Carpeta generada automáticamente con las gráficas (300 dpi)
    ├── fig1_superficie_3d.png / .pdf
    ├── fig2_curvas_nivel_2d.png / .pdf
    ├── fig3_convergencia_alpha.png / .pdf
    └── fig4_ajuste_neurona.png / .pdf
```

### Flujo de Ejecución
1. `main.py` genera los 40 datos sintéticos reproducibles (`semilla=42`) y construye la función `L(w, b)`.
2. Calcula $\nabla L(P_0)$, normaliza el vector de prueba $\mathbf{v} \to \mathbf{u}$, evalúa $D_{\mathbf{u}}L(P_0)$ y comprueba el manejo de excepción ante $\mathbf{v} = (0, 0)$.
3. Ejecuta la verificación computacional del teorema $-\|\nabla L\| \le D_{\mathbf{u}}L \le \|\nabla L\|$ con 1,000 vectores aleatorios.
4. Genera la **tabla comparativa** entre el gradiente analítico exacto (a mano) y el numérico (Python) variando $h \in \{10^{-1}, 10^{-2}, 10^{-4}, 10^{-6}, 10^{-8}\}$ con el porcentaje de error relativo.
5. Ejecuta el Descenso del Gradiente para la tasa principal $\alpha$, imprime las primeras 2 iteraciones (para cotejo manual), compara distintas tasas $\alpha$ y contrasta contra una dirección subóptima desviada $55^\circ$.
6. Llama a `graficas.py` para exportar automáticamente las 4 figuras en `.png` y `.pdf` a **300 dpi** dentro de `figuras/`.

---

## 3. Instalación y Ejecución

### Requisitos previos
- Python 3.9 o superior.

### Instalar dependencias
```bash
pip install -r requirements.txt
```

### Ejecutar la simulación estándar
```bash
python main.py
```

### Ejecutar en Modo Interactivo (para cambios en vivo en la defensa)
```bash
python main.py --interactivo
```
Este modo pregunta en consola el punto inicial $P_0(w_0, b_0)$, el vector dirección $\mathbf{v}(v_x, v_y)$ y la tasa de aprendizaje $\alpha$ (presionando `Enter` se conserva el valor por defecto), recalcula todo y regenera las gráficas al instante.

---

## 4. Guía para la Defensa Técnica en Vivo

Durante la presentación, el docente pedirá modificar en tiempo real **un parámetro** ($P_0$, $\mathbf{v}$ o $\alpha$) y explicar su impacto **matemático y gráfico**. Pueden hacer el cambio de dos formas:
- Ejecutando `python main.py --interactivo`, o
- Editando el bloque `CONFIGURACIÓN RÁPIDA` al inicio de `main.py` y corriendo `python main.py`.

### A. Si el docente pide cambiar el Punto Inicial $P_0 = (w_0, b_0)$
- **Ejemplo de prueba:** Cambiar de `(0.0, 0.0)` a `(6.0, -1.0)` o `(-2.0, 5.0)`.
- **Impacto matemático:** Cambian los valores iniciales de $L(P_0)$, $\nabla L(P_0)$ y $D_{\mathbf{u}}L(P_0)$. Sin embargo, como $L(w, b)$ es una función **estrictamente convexa** (un paraboloide elíptico con un único mínimo global), el algoritmo **converge siempre al mismo mínimo óptimo $(w^*, b^*) \approx (3.0, 1.5)$**, aunque puede requerir más o menos iteraciones según qué tan lejos inicie.
- **Impacto gráfico:** En la **Figura 1 (3D)** y **Figura 2 (2D)** la malla se reajusta automáticamente, el punto amarillo $P_0$ se traslada a la nueva coordenada y la trayectoria roja desciende perpendicularmente a las curvas de nivel hasta el mismo punto estrella $P^*$.

### B. Si el docente pide cambiar el Vector Dirección $\mathbf{v} = (v_x, v_y)$
- **Ejemplo de prueba 1 (Dirección válida):** Cambiar `(3.0, 4.0)` a `(-1.0, -1.0)` o `(1.0, -2.0)`.
  - **Impacto matemático:** El programa normaliza $\mathbf{u} = \mathbf{v}/\|\mathbf{v}\|$ para garantizar $\|\mathbf{u}\| = 1$ (si no se normaliza, $D_{\mathbf{u}}L$ quedaría escalada artificialmente por la magnitud de $\mathbf{v}$).
  - Si $D_{\mathbf{u}}L(P_0) < 0$, moverse en dirección $\mathbf{u}$ **reduce** la pérdida; si $D_{\mathbf{u}}L(P_0) > 0$, **aumenta** la pérdida; si $D_{\mathbf{u}}L(P_0) = 0$, $\mathbf{u}$ es **tangente** a la curva de nivel. Siempre se cumple $-\|\nabla L\| \le D_{\mathbf{u}}L \le \|\nabla L\|$.
  - **Impacto gráfico:** En la **Figura 2 (2D)** la flecha morada $\mathbf{u}$ gira hacia la nueva dirección y actualiza el valor de $D_{\mathbf{u}}L$ en la leyenda. La trayectoria roja de Descenso del Gradiente **no cambia**, porque siempre sigue $-\nabla L$.
- **Ejemplo de prueba 2 (Vector nulo):** Ingresar `(0.0, 0.0)`.
  - **Impacto:** Se dispara la validación de `normalizar_vector()` con `ValueError`, evitando una división por cero.

### C. Si el docente pide cambiar la Tasa de Aprendizaje $\alpha$
- **$\alpha$ muy pequeña (ej. `0.01` o `0.02`):**
  - *Matemático:* Los pasos $-\alpha\nabla L$ son diminutos; la convergencia es garantizada pero muy lenta (necesita cientos de iteraciones).
  - *Gráfico:* En la **Figura 3**, la curva baja lentamente y puede no alcanzar el mínimo en `max_iter`.
- **$\alpha$ bien calibrada (ej. `0.25`):**
  - *Matemático:* Balance óptimo entre velocidad y estabilidad; converge suavemente en pocas iteraciones.
  - *Gráfico:* En la **Figura 3**, la pérdida cae rápidamente hasta estabilizarse en el mínimo.
- **$\alpha$ demasiado grande (ej. `0.85` o `1.2`):**
  - *Matemático:* Los pasos son tan grandes que el algoritmo "salta" al otro lado del valle del paraboloide (oscilación) o incluso **diverge** ($L \to \infty$). El código detecta la divergencia y detiene el ciclo de forma segura (`estado="divergio"`).
  - *Gráfico:* En la **Figura 3**, la curva oscila bruscamente o se dispara hacia arriba.
