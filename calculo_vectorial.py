"""Módulo matemático de cálculo vectorial para NeuroGrad (implementación propia)."""

from typing import Callable, Dict, List, Tuple
import numpy as np


def derivada_parcial_peso(
    funcion: Callable[[float, float], float],
    peso: float,
    sesgo: float,
    paso_h: float = 1e-5,
) -> float:
    """Aproxima ∂f/∂w mediante diferencias finitas centradas."""
    if paso_h <= 0:
        raise ValueError("El paso_h debe ser mayor que cero.")
    return float((funcion(peso + paso_h, sesgo) - funcion(peso - paso_h, sesgo)) / (2.0 * paso_h))


def derivada_parcial_sesgo(
    funcion: Callable[[float, float], float],
    peso: float,
    sesgo: float,
    paso_h: float = 1e-5,
) -> float:
    """Aproxima ∂f/∂b mediante diferencias finitas centradas."""
    if paso_h <= 0:
        raise ValueError("El paso_h debe ser mayor que cero.")
    return float((funcion(peso, sesgo + paso_h) - funcion(peso, sesgo - paso_h)) / (2.0 * paso_h))


def calcular_gradiente(
    funcion: Callable[[float, float], float],
    punto: Tuple[float, float],
    paso_h: float = 1e-5,
) -> np.ndarray:
    """Retorna el vector gradiente ∇f(w, b) = [∂f/∂w, ∂f/∂b]."""
    if len(punto) != 2:
        raise ValueError("El punto debe tener 2 coordenadas: (peso, sesgo).")
    peso, sesgo = float(punto[0]), float(punto[1])
    df_dw = derivada_parcial_peso(funcion, peso, sesgo, paso_h)
    df_db = derivada_parcial_sesgo(funcion, peso, sesgo, paso_h)
    return np.array([df_dw, df_db], dtype=float)


def normalizar_vector(vector_v: Tuple[float, float]) -> np.ndarray:
    """Valida que v != (0, 0) y retorna el vector unitario u = v / ||v||."""
    vector = np.asarray(vector_v, dtype=float)
    if vector.shape != (2,):
        raise ValueError("El vector dirección debe tener 2 componentes: (vx, vy).")

    norma = float(np.sqrt(vector[0] ** 2 + vector[1] ** 2))
    if np.isclose(norma, 0.0, atol=1e-15):
        raise ValueError("El vector nulo (0, 0) no puede normalizarse (división por cero).")
    return vector / norma


def calcular_derivada_direccional(
    funcion: Callable[[float, float], float],
    punto: Tuple[float, float],
    vector_v: Tuple[float, float],
    paso_h: float = 1e-5,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Calcula D_u f = ∇f · u y retorna (valor_Duf, vector_unitario_u, gradiente)."""
    vector_u = normalizar_vector(vector_v)
    grad = calcular_gradiente(funcion, punto, paso_h)
    valor_duf = float(grad[0] * vector_u[0] + grad[1] * vector_u[1])
    return valor_duf, vector_u, grad


def comprobar_teorema_direccional(
    funcion: Callable[[float, float], float],
    punto: Tuple[float, float],
    cantidad_vectores: int = 1000,
    paso_h: float = 1e-5,
    semilla: int = 42,
) -> Dict[str, object]:
    """Verifica -||∇f|| <= D_u f <= ||∇f|| para vectores aleatorios."""
    if cantidad_vectores <= 0:
        raise ValueError("cantidad_vectores debe ser mayor que cero.")

    generador = np.random.default_rng(semilla)
    grad = calcular_gradiente(funcion, punto, paso_h)
    norma_grad = float(np.sqrt(grad[0] ** 2 + grad[1] ** 2))
    margen_flotante = 1e-12

    valores_duf: List[float] = []
    todos_cumplen = True

    for _ in range(cantidad_vectores):
        vector_aleatorio = generador.uniform(-10.0, 10.0, size=2)
        if np.isclose(np.linalg.norm(vector_aleatorio), 0.0):
            vector_aleatorio = np.array([1.0, 0.0])

        valor_duf, _, _ = calcular_derivada_direccional(funcion, punto, tuple(vector_aleatorio), paso_h)
        valores_duf.append(valor_duf)
        if not (-norma_grad - margen_flotante <= valor_duf <= norma_grad + margen_flotante):
            todos_cumplen = False

    return {
        "punto": tuple(punto),
        "gradiente": grad,
        "norma_gradiente": norma_grad,
        "cantidad_vectores": cantidad_vectores,
        "minimo_duf": float(min(valores_duf)),
        "maximo_duf": float(max(valores_duf)),
        "todos_cumplen": todos_cumplen,
    }


def entrenar_descenso_gradiente(
    funcion: Callable[[float, float], float],
    punto_inicial: Tuple[float, float],
    tasa_aprendizaje: float = 0.35,
    tolerancia: float = 1e-4,
    max_iteraciones: int = 400,
    paso_h: float = 1e-5,
    limite_divergencia: float = 1e6,
) -> Dict[str, object]:
    """Ejecuta P_{k+1} = P_k - alpha * ∇f(P_k) con control de paro y divergencia."""
    if tasa_aprendizaje <= 0:
        raise ValueError("La tasa_aprendizaje (alpha) debe ser mayor que cero.")
    if tolerancia <= 0:
        raise ValueError("La tolerancia debe ser mayor que cero.")
    if max_iteraciones <= 0:
        raise ValueError("max_iteraciones debe ser un entero positivo.")

    punto_actual = np.array([float(punto_inicial[0]), float(punto_inicial[1])], dtype=float)
    perdida_actual = float(funcion(punto_actual[0], punto_actual[1]))

    trayectoria = [punto_actual.copy()]
    historial_perdida = [perdida_actual]
    historial_norma_grad: List[float] = []
    estado = "max_iteraciones"

    for _ in range(1, max_iteraciones + 1):
        grad = calcular_gradiente(funcion, (punto_actual[0], punto_actual[1]), paso_h)
        norma_grad = float(np.sqrt(grad[0] ** 2 + grad[1] ** 2))
        historial_norma_grad.append(norma_grad)

        if norma_grad < tolerancia:
            estado = "convergio"
            break

        punto_siguiente = punto_actual - tasa_aprendizaje * grad
        perdida_siguiente = float(funcion(punto_siguiente[0], punto_siguiente[1]))

        if (
            not np.isfinite(perdida_siguiente)
            or not np.all(np.isfinite(punto_siguiente))
            or abs(perdida_siguiente) > limite_divergencia
        ):
            estado = "divergio"
            break

        punto_actual = punto_siguiente
        perdida_actual = perdida_siguiente
        trayectoria.append(punto_actual.copy())
        historial_perdida.append(perdida_actual)

    return {
        "tasa_aprendizaje": tasa_aprendizaje,
        "punto_inicial": tuple(punto_inicial),
        "punto_final": (float(punto_actual[0]), float(punto_actual[1])),
        "perdida_final": float(perdida_actual),
        "iteraciones": len(trayectoria) - 1,
        "estado": estado,
        "trayectoria": np.array(trayectoria, dtype=float),
        "historial_perdida": np.array(historial_perdida, dtype=float),
        "historial_norma_grad": np.array(historial_norma_grad, dtype=float),
    }


def entrenar_direccion_suboptima(
    funcion: Callable[[float, float], float],
    punto_inicial: Tuple[float, float],
    angulo_desviacion: float = 55.0,
    tasa_aprendizaje: float = 0.35,
    tolerancia: float = 1e-4,
    max_iteraciones: int = 400,
    paso_h: float = 1e-5,
) -> Dict[str, object]:
    """Avanza rotando -∇f un ángulo fijo para comparar contra la dirección óptima."""
    radianes = np.deg2rad(angulo_desviacion)
    matriz_rotacion = np.array(
        [[np.cos(radianes), -np.sin(radianes)], [np.sin(radianes), np.cos(radianes)]],
        dtype=float,
    )

    punto_actual = np.array([float(punto_inicial[0]), float(punto_inicial[1])], dtype=float)
    perdida_actual = float(funcion(punto_actual[0], punto_actual[1]))

    trayectoria = [punto_actual.copy()]
    historial_perdida = [perdida_actual]
    estado = "max_iteraciones"

    for _ in range(1, max_iteraciones + 1):
        grad = calcular_gradiente(funcion, (punto_actual[0], punto_actual[1]), paso_h)
        if float(np.sqrt(grad[0] ** 2 + grad[1] ** 2)) < tolerancia:
            estado = "convergio"
            break

        direccion_desviada = matriz_rotacion @ (-grad)
        punto_siguiente = punto_actual + tasa_aprendizaje * direccion_desviada
        perdida_siguiente = float(funcion(punto_siguiente[0], punto_siguiente[1]))

        if not np.isfinite(perdida_siguiente) or abs(perdida_siguiente) > 1e6:
            estado = "divergio"
            break

        punto_actual = punto_siguiente
        perdida_actual = perdida_siguiente
        trayectoria.append(punto_actual.copy())
        historial_perdida.append(perdida_actual)

    return {
        "angulo_desviacion": angulo_desviacion,
        "tasa_aprendizaje": tasa_aprendizaje,
        "punto_final": (float(punto_actual[0]), float(punto_actual[1])),
        "perdida_final": float(perdida_actual),
        "iteraciones": len(trayectoria) - 1,
        "estado": estado,
        "trayectoria": np.array(trayectoria, dtype=float),
        "historial_perdida": np.array(historial_perdida, dtype=float),
    }


def generar_datos_servidor(
    cantidad_muestras: int = 40,
    peso_real: float = 3.0,
    sesgo_real: float = 1.5,
    ruido_std: float = 0.25,
    semilla: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Genera datos sintéticos: carga de servidor (x) vs. latencia con ruido (y)."""
    generador = np.random.default_rng(semilla)
    cargas = np.linspace(0.10, 1.00, cantidad_muestras)
    ruido = generador.normal(loc=0.0, scale=ruido_std, size=cantidad_muestras)
    latencias = peso_real * cargas + sesgo_real + ruido
    return cargas, latencias


def crear_funcion_perdida_mse(
    cargas: np.ndarray,
    latencias: np.ndarray,
) -> Callable[[float, float], float]:
    """Construye L(w, b) = (1/N) * Σ (w*x_i + b - y_i)^2 para la neurona ŷ = wx + b."""
    if len(cargas) == 0 or len(cargas) != len(latencias):
        raise ValueError("cargas y latencias deben tener el mismo tamaño (> 0).")

    def funcion_perdida(peso: float, sesgo: float) -> float:
        predicciones = peso * cargas + sesgo
        return float(np.mean((predicciones - latencias) ** 2))

    return funcion_perdida


def calcular_gradiente_analitico(
    peso: float,
    sesgo: float,
    cargas: np.ndarray,
    latencias: np.ndarray,
) -> np.ndarray:
    """Gradiente exacto (a mano) del MSE, usado solo para validar contra el numérico."""
    errores = (peso * cargas + sesgo) - latencias
    dL_dw = float(2.0 * np.mean(errores * cargas))
    dL_db = float(2.0 * np.mean(errores))
    return np.array([dL_dw, dL_db], dtype=float)


def comparar_exacto_vs_numerico(
    funcion: Callable[[float, float], float],
    punto: Tuple[float, float],
    cargas: np.ndarray,
    latencias: np.ndarray,
    lista_pasos_h: Tuple[float, ...] = (1e-1, 1e-2, 1e-4, 1e-6, 1e-8),
) -> List[Dict[str, float]]:
    """Compara el gradiente exacto vs. numérico al variar h y calcula el % de error relativo."""
    grad_exacto = calcular_gradiente_analitico(punto[0], punto[1], cargas, latencias)
    norma_exacta = float(np.linalg.norm(grad_exacto))

    tabla: List[Dict[str, float]] = []
    for paso_h in lista_pasos_h:
        grad_num = calcular_gradiente(funcion, punto, paso_h)
        error_abs = float(np.linalg.norm(grad_num - grad_exacto))
        error_rel_pct = (error_abs / norma_exacta * 100.0) if norma_exacta > 0 else 0.0
        tabla.append(
            {
                "paso_h": paso_h,
                "dL_dw_exacto": float(grad_exacto[0]),
                "dL_dw_num": float(grad_num[0]),
                "dL_db_exacto": float(grad_exacto[1]),
                "dL_db_num": float(grad_num[1]),
                "error_relativo_pct": error_rel_pct,
            }
        )
    return tabla
