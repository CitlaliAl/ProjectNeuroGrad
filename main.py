"""Programa principal de NeuroGrad (ejecución estándar e interactiva en vivo)."""

import argparse
from typing import List, Tuple
import numpy as np

from calculo_vectorial import (
    calcular_derivada_direccional,
    calcular_gradiente,
    calcular_gradiente_analitico,
    comparar_exacto_vs_numerico,
    comprobar_teorema_direccional,
    crear_funcion_perdida_mse,
    entrenar_descenso_gradiente,
    entrenar_direccion_suboptima,
    generar_datos_servidor,
)
from graficas import (
    graficar_convergencia,
    graficar_curvas_nivel_2d,
    graficar_superficie_3d,
    obtener_siguiente_carpeta_ejemplo,
)


# =============================================================================
# CONFIGURACIÓN RÁPIDA 
# =============================================================================
PUNTO_INICIAL: Tuple[float, float] = (0.0, 0.0)
VECTOR_DIRECCION: Tuple[float, float] = (4.0, -1.0)
TASA_APRENDIZAJE_OPTIMA: float = 0.35
TASAS_COMPARACION: List[float] = [0.02, 0.35, 0.85]
PASO_H: float = 1e-5
TOLERANCIA: float = 1e-4
MAX_ITERACIONES: int = 400
CARPETA_BASE_FIGURAS: str = "figuras"


def _leer_numero(mensaje: str, defecto: float, solo_positivo: bool = False) -> float:
    """Lee un número desde consola validando formato y rango; Enter conserva el defecto."""
    while True:
        entrada = input(f"  {mensaje} [{defecto}]: ").strip()
        if entrada == "":
            return defecto
        try:
            valor = float(entrada)
            if not np.isfinite(valor):
                print("    [Aviso] Ingresa un número finito válido.")
                continue
            if solo_positivo and valor <= 0:
                print("    [Aviso] El valor debe ser estrictamente mayor que cero.")
                continue
            return valor
        except ValueError:
            print("    [Aviso] Entrada no numérica. Intenta de nuevo.")


def solicitar_parametros_en_vivo() -> Tuple[Tuple[float, float], Tuple[float, float], float, List[float]]:
    """Solicita P0, vector dirección v y alpha en consola con validación robusta."""
    print("\n" + "=" * 72)
    print("  MODO INTERACTIVO EN VIVO (Presiona Enter para conservar el valor)")
    print("=" * 72)

    peso_inicial = _leer_numero("Peso inicial w0", PUNTO_INICIAL[0])
    sesgo_inicial = _leer_numero("Sesgo inicial b0", PUNTO_INICIAL[1])

    while True:
        vx = _leer_numero("Componente vx del vector dirección v", VECTOR_DIRECCION[0])
        vy = _leer_numero("Componente vy del vector dirección v", VECTOR_DIRECCION[1])
        if np.isclose(vx, 0.0) and np.isclose(vy, 0.0):
            print("    [Aviso] El vector (0, 0) es nulo y no puede normalizarse. Ingresa otro.")
            continue
        break

    tasa_optima = _leer_numero("Tasa de aprendizaje principal (alpha)", TASA_APRENDIZAJE_OPTIMA, solo_positivo=True)

    tasas = []
    for tasa in [0.02, tasa_optima, 0.85]:
        if tasa not in tasas:
            tasas.append(tasa)

    return (peso_inicial, sesgo_inicial), (vx, vy), tasa_optima, tasas


def ejecutar_simulacion(
    punto_inicial: Tuple[float, float],
    vector_direccion: Tuple[float, float],
    tasa_optima: float,
    tasas_comparacion: List[float],
    tolerancia: float = TOLERANCIA,
    max_iteraciones: int = MAX_ITERACIONES,
    paso_h: float = PASO_H,
) -> str:
    """Ejecuta el flujo completo de cálculo, validación y exportación de gráficas."""
    print("\n" + "=" * 72)
    print("  NEUROGRAD: OPTIMIZACIÓN DE UNA NEURONA ARTIFICIAL (DESCENSO DEL GRADIENTE)")
    print("=" * 72)

    # 1. Datos sintéticos y función de pérdida MSE
    cargas, latencias = generar_datos_servidor(
        cantidad_muestras=40, peso_real=3.0, sesgo_real=1.5, ruido_std=0.25, semilla=42
    )
    funcion_perdida = crear_funcion_perdida_mse(cargas, latencias)

    print(f"\n[1] MODELO DE NEURONA ARTIFICIAL (Carga de Servidor vs. Latencia)")
    print(f"    Muestras sintéticas N = {len(cargas)}  |  Relación real: y = 3.0x + 1.5 + ruido")
    print(f"    Punto inicial P0      = ({punto_inicial[0]:.4f}, {punto_inicial[1]:.4f})")
    print(f"    Pérdida inicial L(P0) = {funcion_perdida(punto_inicial[0], punto_inicial[1]):.6f}")

    # 2. Gradiente numérico, normalización y derivada direccional
    valor_duf, vector_u, grad_p0 = calcular_derivada_direccional(
        funcion_perdida, punto_inicial, vector_direccion, paso_h
    )
    norma_grad = float(np.linalg.norm(grad_p0))

    print(f"\n[2] GRADIENTE Y DERIVADA DIRECCIONAL EN P0")
    print(f"    ∇L(P0) numérico       = ({grad_p0[0]:.6f}, {grad_p0[1]:.6f})")
    print(f"    ||∇L(P0)||            = {norma_grad:.6f}")
    print(f"    Vector prueba v       = ({vector_direccion[0]:.4f}, {vector_direccion[1]:.4f})")
    print(f"    Vector normalizado u  = ({vector_u[0]:.6f}, {vector_u[1]:.6f})  (||u|| = {np.linalg.norm(vector_u):.6f})")
    print(f"    Derivada direccional  = D_u L(P0) = {valor_duf:.6f}")

    try:
        calcular_derivada_direccional(funcion_perdida, punto_inicial, (0.0, 0.0), paso_h)
    except ValueError as error:
        print(f"    Validación v=(0,0)    : OK -> {error}")

    # 3. Comprobación del teorema -||∇L|| <= D_u L <= ||∇L||
    teorema = comprobar_teorema_direccional(funcion_perdida, punto_inicial, cantidad_vectores=1000, paso_h=paso_h)
    print(f"\n[3] COMPROBACIÓN DEL TEOREMA: -||∇L|| <= D_u L <= ||∇L||")
    print(f"    Vectores aleatorios   = {teorema['cantidad_vectores']}")
    print(f"    Rango teórico         = [{-teorema['norma_gradiente']:.6f}, +{teorema['norma_gradiente']:.6f}]")
    print(f"    Rango observado       = [{teorema['minimo_duf']:.6f}, +{teorema['maximo_duf']:.6f}]")
    print(f"    ¿Todos cumplen?       = {'SÍ (VERIFICADO)' if teorema['todos_cumplen'] else 'NO'}")

    # 4. Validación analítica vs. numérica al variar h
    tabla_h = comparar_exacto_vs_numerico(funcion_perdida, punto_inicial, cargas, latencias)
    print(f"\n[4] VALIDACIÓN ANALÍTICA VS. NUMÉRICA EN P0 (AL VARIAR h)")
    print(f"    {'h':>10} | {'∂L/∂w Exacto':>13} | {'∂L/∂w Num.':>13} | {'∂L/∂b Exacto':>13} | {'∂L/∂b Num.':>13} | {'Error Rel. (%)':>14}")
    print("    " + "-" * 88)
    for fila in tabla_h:
        print(
            f"    {fila['paso_h']:>10.1e} | {fila['dL_dw_exacto']:>13.6f} | {fila['dL_dw_num']:>13.6f} | "
            f"{fila['dL_db_exacto']:>13.6f} | {fila['dL_db_num']:>13.6f} | {fila['error_relativo_pct']:>13.8f}%"
        )

    # 5. Descenso del Gradiente y comparación de tasas/direcciones
    res_optimo = entrenar_descenso_gradiente(
        funcion_perdida, punto_inicial, tasa_optima, tolerancia, max_iteraciones, paso_h
    )
    res_suboptimo = entrenar_direccion_suboptima(
        funcion_perdida, punto_inicial, 55.0, tasa_optima, tolerancia, max_iteraciones, paso_h
    )

    print(f"\n[5] DETALLE DE LAS PRIMERAS 2 ITERACIONES (alpha = {tasa_optima})")
    tray = res_optimo["trayectoria"]
    for k in range(min(2, len(tray) - 1)):
        wk, bk = float(tray[k, 0]), float(tray[k, 1])
        grad_num = calcular_gradiente(funcion_perdida, (wk, bk), paso_h)
        grad_exa = calcular_gradiente_analitico(wk, bk, cargas, latencias)
        wk1, bk1 = float(tray[k + 1, 0]), float(tray[k + 1, 1])
        print(f"    Iteración {k + 1}:")
        print(f"      P_{k}        = ({wk:.6f}, {bk:.6f})  |  L(P_{k}) = {funcion_perdida(wk, bk):.6f}")
        print(f"      ∇L num.    = ({grad_num[0]:.6f}, {grad_num[1]:.6f})")
        print(f"      ∇L exacto  = ({grad_exa[0]:.6f}, {grad_exa[1]:.6f})")
        print(f"      P_{k + 1}        = ({wk1:.6f}, {bk1:.6f})  |  L(P_{k + 1}) = {funcion_perdida(wk1, bk1):.6f}")

    resultados_tasas = [
        entrenar_descenso_gradiente(funcion_perdida, punto_inicial, tasa, tolerancia, max_iteraciones, paso_h)
        for tasa in tasas_comparacion
    ]

    print(f"\n[6] COMPARACIÓN DE TASAS DE APRENDIZAJE (alpha) Y DIRECCIÓN SUBÓPTIMA")
    print(f"    {'Método / alpha':<24} | {'Estado':<16} | {'Iter.':>6} | {'w final':>9} | {'b final':>9} | {'L final':>10}")
    print("    " + "-" * 86)
    for res in resultados_tasas:
        wf, bf = res["punto_final"]
        print(
            f"    {'-∇L (alpha=' + str(res['tasa_aprendizaje']) + ')':<24} | {res['estado']:<16} | "
            f"{res['iteraciones']:>6d} | {wf:>9.4f} | {bf:>9.4f} | {res['perdida_final']:>10.6f}"
        )
    wfs, bfs = res_suboptimo["punto_final"]
    print(
        f"    {'Subóptima (55°, a=' + str(tasa_optima) + ')':<24} | {res_suboptimo['estado']:<16} | "
        f"{res_suboptimo['iteraciones']:>6d} | {wfs:>9.4f} | {bfs:>9.4f} | {res_suboptimo['perdida_final']:>10.6f}"
    )

    # 6. Exportar gráficas en figuras/ejemploN/
    carpeta_destino = obtener_siguiente_carpeta_ejemplo(CARPETA_BASE_FIGURAS)
    print(f"\n[7] EXPORTANDO GRÁFICAS (300 DPI) EN './{carpeta_destino}/'")
    r1 = graficar_superficie_3d(funcion_perdida, res_optimo, carpeta_destino)
    r2 = graficar_curvas_nivel_2d(
        funcion_perdida, res_optimo, vector_u, valor_duf, res_suboptimo, paso_h, carpeta_destino
    )
    r3 = graficar_convergencia(resultados_tasas, carpeta_destino)

    for nombre, (png, pdf) in [
        ("Figura 1 (3D Superficie)", r1),
        ("Figura 2 (2D Curvas de Nivel)", r2),
        ("Figura 3 (Convergencia alpha)", r3),
    ]:
        print(f"    ✓ {nombre:<30} -> {png}  |  {pdf}")

    print("\nSimulación completada exitosamente.\n")
    return carpeta_destino


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroGrad: Simulador de Descenso del Gradiente.")
    parser.add_argument(
        "--interactivo",
        action="store_true",
        help="Solicita P0, vector dirección v y alpha por consola.",
    )
    args = parser.parse_args()

    try:
        if args.interactivo:
            p0, vector_v, tasa_opt, tasas_comp = solicitar_parametros_en_vivo()
        else:
            p0, vector_v, tasa_opt, tasas_comp = (
                PUNTO_INICIAL,
                VECTOR_DIRECCION,
                TASA_APRENDIZAJE_OPTIMA,
                TASAS_COMPARACION,
            )
        ejecutar_simulacion(p0, vector_v, tasa_opt, tasas_comp)
    except ValueError as error:
        print(f"\n[ERROR DE ENTRADA] {error}\n")


if __name__ == "__main__":
    main()