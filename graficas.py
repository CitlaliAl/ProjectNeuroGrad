"""Módulo de visualización de NeuroGrad (exportación PNG y PDF a 300 DPI)."""

import os
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from calculo_vectorial import calcular_gradiente


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.fontsize": 9.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    }
)


def obtener_siguiente_carpeta_ejemplo(carpeta_base: str = "figuras") -> str:
    """Crea y retorna la siguiente carpeta disponible: figuras/ejemplo1, ejemplo2, ..."""
    os.makedirs(carpeta_base, exist_ok=True)
    numero = 1
    while os.path.exists(os.path.join(carpeta_base, f"ejemplo{numero}")):
        numero += 1
    carpeta_destino = os.path.join(carpeta_base, f"ejemplo{numero}")
    os.makedirs(carpeta_destino, exist_ok=True)
    return carpeta_destino


def _calcular_limites_malla(
    trayectoria: np.ndarray,
    trayectoria_extra: Optional[np.ndarray] = None,
    margen: float = 1.2,
) -> Tuple[float, float, float, float]:
    """Ajusta los límites (w, b) de la malla para encuadrar cualquier punto inicial P0."""
    puntos = trayectoria
    if trayectoria_extra is not None and len(trayectoria_extra) > 0:
        puntos = np.vstack([trayectoria, trayectoria_extra])

    return (
        float(np.min(puntos[:, 0])) - margen,
        float(np.max(puntos[:, 0])) + margen,
        float(np.min(puntos[:, 1])) - margen,
        float(np.max(puntos[:, 1])) + margen,
    )


def _evaluar_malla(
    funcion: Callable[[float, float], float],
    w_min: float,
    w_max: float,
    b_min: float,
    b_max: float,
    resolucion: int = 80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evalúa z = L(w, b) sobre una malla bidimensional."""
    malla_w, malla_b = np.meshgrid(
        np.linspace(w_min, w_max, resolucion),
        np.linspace(b_min, b_max, resolucion),
    )
    malla_z = np.zeros_like(malla_w)
    for i in range(malla_w.shape[0]):
        for j in range(malla_w.shape[1]):
            malla_z[i, j] = funcion(float(malla_w[i, j]), float(malla_b[i, j]))
    return malla_w, malla_b, malla_z


def _guardar_figura(
    figura: plt.Figure,
    carpeta_salida: str,
    subcarpeta: str,
    nombre_archivo: str,
) -> Tuple[str, str]:
    """Guarda la figura en PNG y PDF a 300 DPI dentro de ejemploN_<subcarpeta>/."""
    nombre_ejemplo = os.path.basename(os.path.normpath(carpeta_salida))
    carpeta_final = os.path.join(carpeta_salida, f"{nombre_ejemplo}_{subcarpeta}")
    os.makedirs(carpeta_final, exist_ok=True)
    ruta_png = os.path.join(carpeta_final, f"{nombre_archivo}.png")
    ruta_pdf = os.path.join(carpeta_final, f"{nombre_archivo}.pdf")
    figura.savefig(ruta_png, dpi=300, bbox_inches="tight")
    figura.savefig(ruta_pdf, dpi=300, bbox_inches="tight")
    plt.close(figura)
    return ruta_png, ruta_pdf


def graficar_superficie_3d(
    funcion: Callable[[float, float], float],
    resultado_gd: Dict[str, object],
    carpeta_salida: str,
) -> Tuple[str, str]:
    """Figura 1 (3D): Superficie z = L(w, b) con la trayectoria de optimización."""
    trayectoria = resultado_gd["trayectoria"]
    perdidas = resultado_gd["historial_perdida"]
    tasa = resultado_gd["tasa_aprendizaje"]

    w_min, w_max, b_min, b_max = _calcular_limites_malla(trayectoria, margen=1.3)
    malla_w, malla_b, malla_z = _evaluar_malla(funcion, w_min, w_max, b_min, b_max, resolucion=75)

    figura = plt.figure(figsize=(9.5, 6.8))
    ejes = figura.add_subplot(111, projection="3d")

    superficie = ejes.plot_surface(
        malla_w, malla_b, malla_z, cmap="viridis", alpha=0.78, edgecolor="none", antialiased=True
    )

    z_base = float(np.min(malla_z)) - 0.08 * (float(np.max(malla_z)) - float(np.min(malla_z)))
    ejes.contour(malla_w, malla_b, malla_z, zdir="z", offset=z_base, levels=14, cmap="viridis", alpha=0.55)

    desfase_z = 0.01 * (float(np.max(malla_z)) - float(np.min(malla_z)))
    ejes.plot(
        trayectoria[:, 0],
        trayectoria[:, 1],
        perdidas + desfase_z,
        color="#E63946",
        linewidth=2.5,
        marker="o",
        markersize=3.2,
        markevery=max(1, len(trayectoria) // 25),
        label=f"Trayectoria Descenso del Gradiente ($\\alpha={tasa}$)",
        zorder=10,
    )

    ejes.scatter(
        trayectoria[0, 0], trayectoria[0, 1], perdidas[0] + desfase_z,
        color="#FFB703", edgecolors="black", s=95, zorder=15,
        label=f"Punto inicial $P_0({trayectoria[0, 0]:.2f}, {trayectoria[0, 1]:.2f})$",
    )
    ejes.scatter(
        trayectoria[-1, 0], trayectoria[-1, 1], perdidas[-1] + desfase_z,
        color="#00F5D4", edgecolors="black", marker="*", s=190, zorder=15,
        label=f"Mínimo $P^*({trayectoria[-1, 0]:.2f}, {trayectoria[-1, 1]:.2f})$",
    )

    barra = figura.colorbar(superficie, ax=ejes, shrink=0.62, pad=0.10)
    barra.set_label("Error cuadrático medio $L(w, b)$", fontsize=10)

    ejes.set_title("Superficie de Pérdida $L(w, b)$ y Trayectoria de Optimización (3D)", pad=14)
    ejes.set_xlabel("Peso $w$", labelpad=9)
    ejes.set_ylabel("Sesgo $b$", labelpad=9)
    ejes.set_zlabel("Pérdida $L(w, b)$", labelpad=9)
    ejes.set_zlim(z_base, float(np.max(malla_z)) * 1.03)
    ejes.view_init(elev=28, azim=132)
    ejes.legend(loc="upper right", framealpha=0.92)

    return _guardar_figura(figura, carpeta_salida, "figura3D", "fig1_superficie_3d")


def graficar_curvas_nivel_2d(
    funcion: Callable[[float, float], float],
    resultado_gd: Dict[str, object],
    vector_u: np.ndarray,
    valor_duf: float,
    resultado_suboptimo: Optional[Dict[str, object]] = None,
    paso_h: float = 1e-5,
    carpeta_salida: str = "figuras",
) -> Tuple[str, str]:
    """Figura 2 (2D): Curvas de nivel, campo vectorial ∇L, vector u y pasos del algoritmo."""
    trayectoria = resultado_gd["trayectoria"]
    tray_sub = resultado_suboptimo["trayectoria"] if resultado_suboptimo is not None else None
    p0 = trayectoria[0]
    p_fin = trayectoria[-1]

    w_min, w_max, b_min, b_max = _calcular_limites_malla(trayectoria, tray_sub, margen=1.1)
    malla_w, malla_b, malla_z = _evaluar_malla(funcion, w_min, w_max, b_min, b_max, resolucion=110)

    figura, ejes = plt.subplots(figsize=(9.0, 6.8))

    niveles = np.geomspace(max(float(np.min(malla_z)) + 1e-3, 1e-2), float(np.max(malla_z)), 18)
    relleno = ejes.contourf(malla_w, malla_b, malla_z, levels=niveles, cmap="YlGnBu_r", alpha=0.82)
    contornos = ejes.contour(malla_w, malla_b, malla_z, levels=niveles[::2], colors="#1D3557", linewidths=0.75, alpha=0.7)
    ejes.clabel(contornos, inline=True, fontsize=8, fmt="%.1f")

    barra = figura.colorbar(relleno, ax=ejes, pad=0.02)
    barra.set_label("Pérdida $L(w, b)$", fontsize=10)

    # Campo vectorial normalizado de ∇L(w, b)
    wq, bq = np.meshgrid(np.linspace(w_min + 0.2, w_max - 0.2, 14), np.linspace(b_min + 0.2, b_max - 0.2, 14))
    u_campo, v_campo = np.zeros_like(wq), np.zeros_like(bq)
    for i in range(wq.shape[0]):
        for j in range(wq.shape[1]):
            grad = calcular_gradiente(funcion, (float(wq[i, j]), float(bq[i, j])), paso_h)
            norma = float(np.linalg.norm(grad))
            if norma > 1e-12:
                u_campo[i, j] = grad[0] / norma
                v_campo[i, j] = grad[1] / norma

    ejes.quiver(
        wq, bq, u_campo, v_campo, color="#2B2D42", alpha=0.42, scale=26, width=0.0032,
        label="Campo vectorial $\\nabla L(w, b)$ (dirección unitaria)",
    )

    if resultado_suboptimo is not None:
        angulo = resultado_suboptimo["angulo_desviacion"]
        ejes.plot(
            tray_sub[:, 0], tray_sub[:, 1], color="#F77F00", linestyle="--", linewidth=2.0, alpha=0.9,
            label=f"Dirección subóptima (desviada {angulo:.0f}°)", zorder=8,
        )

    ejes.plot(
        trayectoria[:, 0], trayectoria[:, 1], color="#E63946", linewidth=2.4, marker="o", markersize=3.8,
        markevery=max(1, len(trayectoria) // 25), zorder=10,
        label=f"Descenso del Gradiente ($-\\nabla L$, $\\alpha={resultado_gd['tasa_aprendizaje']}$)",
    )

    escala = 0.16 * min(w_max - w_min, b_max - b_min)
    grad_p0 = calcular_gradiente(funcion, (float(p0[0]), float(p0[1])), paso_h)
    dir_optima = -grad_p0 / max(float(np.linalg.norm(grad_p0)), 1e-12)

    ejes.quiver(
        p0[0], p0[1], vector_u[0] * escala, vector_u[1] * escala,
        angles="xy", scale_units="xy", scale=1, color="#7209B7", width=0.007, zorder=14,
        label=f"Vector prueba $\\mathbf{{u}}=({vector_u[0]:.2f}, {vector_u[1]:.2f})$ ($D_{{\\mathbf{{u}}}}L={valor_duf:.2f}$)",
    )
    ejes.quiver(
        p0[0], p0[1], dir_optima[0] * escala, dir_optima[1] * escala,
        angles="xy", scale_units="xy", scale=1, color="#2A9D8F", width=0.007, zorder=14,
        label="Dirección óptima de descenso ($-\\nabla L / \\|\\nabla L\\|$)",
    )

    ejes.scatter(
        p0[0], p0[1], color="#FFB703", edgecolors="black", s=95, zorder=15,
        label=f"Inicio $P_0({p0[0]:.2f}, {p0[1]:.2f})$",
    )
    ejes.scatter(
        p_fin[0], p_fin[1], color="#00F5D4", edgecolors="black", marker="*", s=195, zorder=15,
        label=f"Mínimo $P^*({p_fin[0]:.2f}, {p_fin[1]:.2f})$",
    )

    ejes.set_title("Curvas de Nivel, Campo Vectorial $\\nabla L(w, b)$ y Trayectoria de Optimización (2D)")
    ejes.set_xlabel("Peso $w$")
    ejes.set_ylabel("Sesgo $b$")
    ejes.set_xlim(w_min, w_max)
    ejes.set_ylim(b_min, b_max)
    ejes.legend(loc="best", framealpha=0.92, fontsize=8.5)

    return _guardar_figura(figura, carpeta_salida, "figura2D", "fig2_curvas_nivel_2d")


def graficar_convergencia(
    resultados_tasas: List[Dict[str, object]],
    carpeta_salida: str,
) -> Tuple[str, str]:
    """Figura 3 (Convergencia): Iteraciones vs. L(w, b) comparando tasas de aprendizaje."""
    figura, ejes = plt.subplots(figsize=(9.0, 5.6))

    colores = ["#457B9D", "#2A9D8F", "#E63946", "#F77F00", "#7209B7"]
    estilos = ["-", "-", "--", "-.", ":"]

    perdida_inicial = float(resultados_tasas[0]["historial_perdida"][0])
    techo_y = max(perdida_inicial * 2.5, 1.0)

    for indice, res in enumerate(resultados_tasas):
        tasa = res["tasa_aprendizaje"]
        estado = res["estado"]
        perdidas = res["historial_perdida"]
        iteraciones = np.arange(len(perdidas))

        etiqueta = {
            "convergio": f"convergió en {res['iteraciones']} iter.",
            "max_iteraciones": f"lento ({res['iteraciones']} iter., $L={res['perdida_final']:.3f}$)",
            "divergio": f"divergió (iter. {res['iteraciones']})",
        }.get(estado, estado)

        ejes.plot(
            iteraciones,
            np.clip(perdidas, 0, techo_y * 1.2),
            color=colores[indice % len(colores)],
            linestyle=estilos[indice % len(estilos)],
            linewidth=2.3,
            label=f"$\\alpha = {tasa}$ — {etiqueta}",
        )

    ejes.set_title("Convergencia del Descenso del Gradiente según la Tasa de Aprendizaje ($\\alpha$)")
    ejes.set_xlabel("Número de iteraciones ($k$)")
    ejes.set_ylabel("Valor de la función de pérdida $L(w_k, b_k)$")
    ejes.set_ylim(-0.05 * techo_y, techo_y)
    ejes.legend(loc="upper right", framealpha=0.94)

    return _guardar_figura(figura, carpeta_salida, "convergencia", "fig3_convergencia_alpha")
