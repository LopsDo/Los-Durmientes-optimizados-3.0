import re
import numpy as np
import pandas as pd
import sympy as sp
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

# Plotly permite gráficos interactivos: zoom, mover, rotar 3D y ver valores con el mouse.
try:
    import plotly.graph_objects as go
    PLOTLY_DISPONIBLE = True
except ImportError:
    go = None
    PLOTLY_DISPONIBLE = False

from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor
)


# =====================================================
# CONFIGURACIÓN GENERAL
# =====================================================

st.set_page_config(
    page_title="Métodos de Optimización",
    page_icon="📉",
    layout="wide"
)

# --- ESTILO VISUAL PROFESIONAL: LOS DURMIENTES ---
st.markdown("""
<style>

/* ==============================
   FONDO GENERAL
============================== */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(160deg, #e8f7fd 0%, #d7eff9 45%, #f7fcff 100%);
    background-attachment: fixed;
}

/* ==============================
   SIDEBAR
============================== */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #eef8ff 0%, #c8e8f8 100%);
    border-right: 1px solid rgba(30, 80, 120, 0.15);
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #0b3d75;
}

/* ==============================
   CONTENEDOR PRINCIPAL
============================== */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

/* ==============================
   TÍTULOS
============================== */
h1, h2, h3 {
    color: #0b3d75;
}

h1 {
    font-weight: 850;
}

/* ==============================
   BANNER LOS DURMIENTES
============================== */
.banner-durmientes {
    background: linear-gradient(120deg, #062b55 0%, #0d4f88 52%, #1684c4 100%);
    border-radius: 22px;
    padding: 30px 36px;
    margin-bottom: 24px;
    color: white;
    box-shadow: 0 10px 28px rgba(0, 50, 100, 0.26);
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,0.18);
}

.banner-durmientes::before {
    content: "";
    position: absolute;
    right: -65px;
    top: -95px;
    width: 300px;
    height: 300px;
    background: rgba(255,255,255,0.11);
    border-radius: 50%;
}

.banner-durmientes::after {
    content: "";
    position: absolute;
    right: 35px;
    bottom: 18px;
    width: 260px;
    height: 90px;
    background: radial-gradient(circle at 30% 50%, rgba(255,255,255,0.22), transparent 55%);
    opacity: 0.55;
}

.banner-content {
    display: flex;
    align-items: center;
    gap: 18px;
    position: relative;
    z-index: 2;
}

.banner-logo {
    width: 76px;
    height: 76px;
    border-radius: 22px;
    background: rgba(255,255,255,0.16);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 40px;
    box-shadow: inset 0 0 20px rgba(255,255,255,0.12);
}

.banner-title {
    font-size: 50px;
    font-weight: 850;
    letter-spacing: 1px;
    line-height: 1.0;
}

.banner-subtitle {
    font-size: 18px;
    opacity: 0.96;
    margin-top: 7px;
}

/* ==============================
   TARJETAS
============================== */
.card {
    background: rgba(255, 255, 255, 0.84);
    border: 1px solid rgba(0, 80, 140, 0.14);
    border-radius: 18px;
    padding: 20px 22px;
    box-shadow: 0 5px 16px rgba(0, 60, 120, 0.08);
    height: 100%;
}

.card-title {
    font-size: 19px;
    font-weight: 850;
    color: #0b3d75;
    margin-bottom: 10px;
}

.card-text {
    font-size: 15px;
    color: #17324d;
    line-height: 1.55;
}

.card-highlight {
    background: rgba(22,132,196,0.10);
    border-left: 4px solid #1684c4;
    padding: 10px 12px;
    border-radius: 10px;
    margin-top: 12px;
}

/* ==============================
   CAJAS NATIVAS STREAMLIT
============================== */
[data-testid="stAlert"] {
    border-radius: 14px;
}

[data-testid="metric-container"] {
    background: rgba(255, 255, 255, 0.88);
    border: 1px solid rgba(0, 80, 140, 0.15);
    border-radius: 16px;
    padding: 14px;
    box-shadow: 0 4px 12px rgba(0, 60, 120, 0.08);
}

[data-testid="stExpander"] {
    background: rgba(255,255,255,0.75);
    border-radius: 14px;
    border: 1px solid rgba(0, 80, 140, 0.12);
}

[data-testid="stDataFrame"] {
    background: rgba(255,255,255,0.88);
    border-radius: 14px;
    border: 1px solid rgba(0, 80, 140, 0.12);
}

.stButton > button {
    border-radius: 12px;
    font-weight: 750;
    padding: 0.60rem 1rem;
}

button[data-baseweb="tab"] {
    font-weight: 750;
    color: #0b3d75;
}

/* ==============================
   FOOTER
============================== */
.footer-durmientes {
    text-align: center;
    color: #55708a;
    font-size: 13px;
    margin-top: 35px;
    padding-top: 15px;
    border-top: 1px solid rgba(0, 80, 140, 0.15);
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# FUNCIONES AUXILIARES DE FORMATO
# =====================================================

def vector_a_texto(v):
    if isinstance(v, str):
        return v
    try:
        v = np.array(v, dtype=float).flatten()
        return "[" + ", ".join([f"{valor:.6f}" for valor in v]) + "]"
    except Exception:
        return str(v)


def formatear_cientifica(valor, decimales=4):
    try:
        if isinstance(valor, str):
            return valor
        if pd.isna(valor):
            return valor
        return f"{float(valor):.{decimales}e}"
    except Exception:
        return valor


def preparar_dataframe_display(df, columnas_cientificas=None, decimales=4):
    if columnas_cientificas is None:
        columnas_cientificas = []
    df_display = df.copy()
    for col in columnas_cientificas:
        if col in df_display.columns:
            df_display[col] = df_display[col].apply(
                lambda x: formatear_cientifica(x, decimales)
            )
    return df_display


# =====================================================
# CONVERSIÓN DE LATEX / PYTHON A SYMPY
# =====================================================

def crear_variables(numero_variables):
    variables = sp.symbols(" ".join([f"x{i+1}" for i in range(numero_variables)]))
    if numero_variables == 1:
        variables = (variables,)
    return variables


def reemplazar_frac_latex(texto):
    while "\\frac" in texto:
        inicio = texto.find("\\frac")
        if inicio == -1:
            break
        pos = inicio + len("\\frac")
        if pos >= len(texto) or texto[pos] != "{":
            break
        nivel = 0
        fin_num = None
        for i in range(pos, len(texto)):
            if texto[i] == "{":
                nivel += 1
            elif texto[i] == "}":
                nivel -= 1
                if nivel == 0:
                    fin_num = i
                    break
        if fin_num is None:
            break
        numerador = texto[pos + 1:fin_num]
        pos_den = fin_num + 1
        if pos_den >= len(texto) or texto[pos_den] != "{":
            break
        nivel = 0
        fin_den = None
        for i in range(pos_den, len(texto)):
            if texto[i] == "{":
                nivel += 1
            elif texto[i] == "}":
                nivel -= 1
                if nivel == 0:
                    fin_den = i
                    break
        if fin_den is None:
            break
        denominador = texto[pos_den + 1:fin_den]
        reemplazo = f"(({numerador})/({denominador}))"
        texto = texto[:inicio] + reemplazo + texto[fin_den + 1:]
    return texto


def convertir_latex_a_texto_sympy(texto):
    expr = texto.strip()
    expr = expr.replace("$", "")
    expr = expr.replace("\\left", "")
    expr = expr.replace("\\right", "")
    expr = expr.replace("\\,", "")
    expr = expr.replace("\\;", "")
    expr = expr.replace("\\:", "")
    expr = expr.replace("\\!", "")
    expr = expr.replace("\\cdot", "*")
    expr = expr.replace("\\times", "*")
    funciones = {
        "\\sin": "sin", "\\cos": "cos", "\\tan": "tan",
        "\\exp": "exp", "\\ln": "log", "\\log": "log"
    }
    for latex_func, sympy_func in funciones.items():
        expr = expr.replace(latex_func, sympy_func)
    expr = reemplazar_frac_latex(expr)
    expr = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", expr)
    expr = re.sub(r"x_\{(\d+)\}", r"x\1", expr)
    expr = re.sub(r"x_(\d+)", r"x\1", expr)
    expr = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", expr)
    expr = re.sub(r"\^([0-9A-Za-z]+)", r"**\1", expr)
    expr = expr.replace("{", "(")
    expr = expr.replace("}", ")")
    expr = re.sub(r"(x\d+)(x\d+)", r"\1*\2", expr)
    return expr


def interpretar_funcion(funcion_texto, numero_variables):
    variables = crear_variables(numero_variables)
    local_dict = {str(var): var for var in variables}
    local_dict.update({
        "x": variables[0], "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
        "sqrt": sp.sqrt, "exp": sp.exp, "log": sp.log, "pi": sp.pi, "e": sp.E
    })
    texto_convertido = convertir_latex_a_texto_sympy(funcion_texto)
    transformations = (
        standard_transformations +
        (implicit_multiplication_application, convert_xor)
    )
    funcion_simbolica = parse_expr(
        texto_convertido, local_dict=local_dict, transformations=transformations
    )
    return variables, funcion_simbolica, texto_convertido


def mostrar_formula(funcion_texto, numero_variables):
    try:
        _, funcion_simbolica, texto_convertido = interpretar_funcion(funcion_texto, numero_variables)
        st.latex(sp.latex(funcion_simbolica))
        return funcion_simbolica, texto_convertido
    except Exception:
        st.warning("La función todavía no se puede interpretar.")
        st.code(funcion_texto)
        return None, funcion_texto


# =====================================================
# FUNCIONES PARA OPTIMIZACIÓN
# =====================================================

def crear_funciones_optimizacion(funcion_texto, numero_variables, tipo_problema):
    variables, funcion_original, texto_convertido = interpretar_funcion(funcion_texto, numero_variables)
    if tipo_problema == "Maximizar":
        funcion_trabajo = -funcion_original
    else:
        funcion_trabajo = funcion_original
    gradiente_simbolico = [sp.diff(funcion_trabajo, var) for var in variables]
    hessiana_simbolica = sp.Matrix(gradiente_simbolico).jacobian(variables)
    f_original = sp.lambdify(variables, funcion_original, "numpy")
    f_trabajo  = sp.lambdify(variables, funcion_trabajo, "numpy")
    gradiente  = sp.lambdify(variables, gradiente_simbolico, "numpy")
    hessiana   = sp.lambdify(variables, hessiana_simbolica, "numpy")
    return {
        "variables": variables,
        "funcion_original": funcion_original,
        "funcion_trabajo": funcion_trabajo,
        "gradiente_simbolico": gradiente_simbolico,
        "hessiana_simbolica": hessiana_simbolica,
        "f_original": f_original,
        "f_trabajo": f_trabajo,
        "gradiente": gradiente,
        "hessiana": hessiana,
        "texto_convertido": texto_convertido
    }


def evaluar_funcion(f, x):
    x = np.array(x, dtype=float).flatten()
    return float(f(*x))


def evaluar_gradiente(gradiente, x):
    x = np.array(x, dtype=float).flatten()
    return np.array(gradiente(*x), dtype=float).flatten()


def evaluar_hessiana(hessiana, x):
    x = np.array(x, dtype=float).flatten()
    return np.array(hessiana(*x), dtype=float)


def evaluar_condiciones_wolfe_en_grid(f, gradiente, xk, dk, alpha_grid, beta_wolfe, sigma_wolfe):
    fx  = evaluar_funcion(f, xk)
    gx  = evaluar_gradiente(gradiente, xk)
    phi0_prime = float(np.dot(gx, dk))
    phi_vals, armijo_vals, derivadas, cumple_1, cumple_2 = [], [], [], [], []
    for alpha in alpha_grid:
        x_alpha      = xk + alpha * dk
        phi_alpha    = evaluar_funcion(f, x_alpha)
        g_alpha      = evaluar_gradiente(gradiente, x_alpha)
        phi_prime_alpha = float(np.dot(g_alpha, dk))
        armijo_alpha = fx + beta_wolfe * alpha * phi0_prime
        phi_vals.append(phi_alpha)
        armijo_vals.append(armijo_alpha)
        derivadas.append(phi_prime_alpha)
        cumple_1.append(phi_alpha <= armijo_alpha)
        cumple_2.append(phi_prime_alpha >= sigma_wolfe * phi0_prime)
    return {
        "phi": np.array(phi_vals),
        "armijo": np.array(armijo_vals),
        "derivada": np.array(derivadas),
        "cumple_1": np.array(cumple_1, dtype=bool),
        "cumple_2": np.array(cumple_2, dtype=bool),
        "phi0": fx,
        "phi0_prime": phi0_prime,
        "sigma_phi0_prime": sigma_wolfe * phi0_prime
    }


def busqueda_wolfe(f, gradiente, x, d, alpha_inicial, beta_wolfe, sigma_wolfe, rho, tipo_busqueda_linea="Wolfe completo"):
    """
    Búsqueda de línea por backtracking.

    - Si tipo_busqueda_linea == "Armijo": acepta alpha cuando cumple Wolfe 1 / Armijo.
    - Si tipo_busqueda_linea == "Wolfe completo": acepta alpha cuando cumple Wolfe 1 y Wolfe 2.
    """
    alpha = alpha_inicial
    max_iter_linea = 80
    gx  = evaluar_gradiente(gradiente, x)
    fx  = evaluar_funcion(f, x)
    derivada_inicial = float(np.dot(gx, d))
    if derivada_inicial >= 0:
        d = -gx
        derivada_inicial = float(np.dot(gx, d))
    intentos = []
    for reducciones in range(max_iter_linea):
        x_nuevo  = x + alpha * d
        f_nuevo  = evaluar_funcion(f, x_nuevo)
        g_nuevo  = evaluar_gradiente(gradiente, x_nuevo)
        derivada_nueva = float(np.dot(g_nuevo, d))
        rhs_armijo     = fx + beta_wolfe * alpha * derivada_inicial
        cumple_armijo   = f_nuevo <= rhs_armijo
        cumple_curvatura = derivada_nueva >= sigma_wolfe * derivada_inicial
        registro = {
            "alpha": float(alpha),
            "phi(alpha)": float(f_nuevo),
            "armijo_rhs": float(rhs_armijo),
            "phi'(alpha)": float(derivada_nueva),
            "cumple_armijo": cumple_armijo,
            "cumple_curvatura": cumple_curvatura
        }
        intentos.append(registro)
        if tipo_busqueda_linea == "Armijo":
            aceptar_alpha = cumple_armijo
        else:
            aceptar_alpha = cumple_armijo and cumple_curvatura

        if aceptar_alpha:
            detalle = {
                "xk": x.copy(), "dk": d.copy(),
                "phi0": float(fx), "phi0_prime": float(derivada_inicial),
                "sigma_phi0_prime": float(sigma_wolfe * derivada_inicial),
                "alpha_aceptado": float(alpha), "intentos": intentos,
                "tipo_busqueda_linea": tipo_busqueda_linea
            }
            return alpha, d, cumple_armijo, cumple_curvatura, reducciones, registro, detalle
        alpha *= rho
    ultimo = intentos[-1]
    detalle = {
        "xk": x.copy(), "dk": d.copy(),
        "phi0": float(fx), "phi0_prime": float(derivada_inicial),
        "sigma_phi0_prime": float(sigma_wolfe * derivada_inicial),
        "alpha_aceptado": float(alpha), "intentos": intentos,
        "tipo_busqueda_linea": tipo_busqueda_linea
    }
    return alpha, d, ultimo["cumple_armijo"], ultimo["cumple_curvatura"], max_iter_linea, ultimo, detalle


def metodo_gradiente(f, gradiente, x0, max_iter, tolerancia, alpha_inicial, beta_wolfe, sigma_wolfe, rho, tipo_busqueda_linea="Wolfe completo"):
    x = np.array(x0, dtype=float)
    historial, trayectoria, detalles_wolfe = [], [x.copy()], []
    for k in range(max_iter + 1):
        g  = evaluar_gradiente(gradiente, x)
        fx = evaluar_funcion(f, x)
        error = np.linalg.norm(g)
        if error < tolerancia:
            historial.append({"k": k, "x(k)": vector_a_texto(x), "f trabajo": fx,
                               "∇f(xk)": vector_a_texto(g), "d(k)": "-", "Alpha": "-",
                               "Reducciones α": "-", "Wolfe 1 / Armijo": "-",
                               "Wolfe 2 / Curvatura": "-", "Error ||∇f||": error})
            return x, fx, k, error, "Norma del gradiente menor que la tolerancia", historial, trayectoria, detalles_wolfe
        if k == max_iter:
            break
        d = -g
        alpha, d, c1, c2, red, info, detalle = busqueda_wolfe(f, gradiente, x, d, alpha_inicial, beta_wolfe, sigma_wolfe, rho, tipo_busqueda_linea)
        detalle["k"] = k
        detalles_wolfe.append(detalle)
        historial.append({"k": k, "x(k)": vector_a_texto(x), "f trabajo": fx,
                           "∇f(xk)": vector_a_texto(g), "d(k)": vector_a_texto(d),
                           "Alpha": alpha, "Reducciones α": red,
                           "Wolfe 1 / Armijo": "Sí" if c1 else "No",
                           "Wolfe 2 / Curvatura": "Sí" if c2 else "No", "Error ||∇f||": error})
        x = x + alpha * d
        trayectoria.append(x.copy())
    g  = evaluar_gradiente(gradiente, x)
    fx = evaluar_funcion(f, x)
    error = np.linalg.norm(g)
    return x, fx, max_iter, error, "Se alcanzó el máximo de iteraciones", historial, trayectoria, detalles_wolfe


def metodo_gradiente_conjugado(f, gradiente, x0, max_iter, tolerancia, alpha_inicial,
                               beta_wolfe, sigma_wolfe, rho, tipo_busqueda_linea="Wolfe completo",
                               hessiana=None):
    """
    Método del gradiente conjugado Fletcher-Reeves.

    Mejora incorporada:
    - Si se entrega Hessiana, se usa un alpha inicial cuadrático:
          alpha = -(g^T d) / (d^T H d)
      y luego igualmente se valida con Armijo/Wolfe.
    - Esto corrige el comportamiento en funciones cuadráticas, donde FR debería
      ser más eficiente que gradiente puro.
    - También se agrega reinicio periódico cada n variables para mantener
      direcciones de descenso en problemas no cuadráticos.
    """

    x = np.array(x0, dtype=float)
    n = len(x)
    g = evaluar_gradiente(gradiente, x)
    d = -g

    historial, trayectoria, detalles_wolfe = [], [x.copy()], []

    for k in range(max_iter + 1):
        fx = evaluar_funcion(f, x)
        error = np.linalg.norm(g)

        if error < tolerancia:
            historial.append({
                "k": k,
                "x(k)": vector_a_texto(x),
                "f trabajo": fx,
                "∇f(xk)": vector_a_texto(g),
                "d(k)": "-",
                "β_FR": "-",
                "Alpha": "-",
                "Reducciones α": "-",
                "Wolfe 1 / Armijo": "-",
                "Wolfe 2 / Curvatura": "-",
                "Error ||∇f||": error
            })
            return x, fx, k, error, "Norma del gradiente menor que la tolerancia", historial, trayectoria, detalles_wolfe

        if k == max_iter:
            break

        # Si la dirección deja de ser de descenso, reiniciamos a -gradiente.
        if np.dot(d, g) >= 0:
            d = -g

        # Alpha inicial mejorado para FR.
        # Para funciones cuadráticas convexas corresponde al paso exacto sobre la recta.
        alpha_linea = alpha_inicial
        alpha_estimado = None

        if hessiana is not None:
            try:
                H = evaluar_hessiana(hessiana, x)
                denom_linea = float(np.dot(d, H.dot(d)))
                numerador_linea = -float(np.dot(g, d))

                if denom_linea > 1e-14:
                    alpha_cuadratico = numerador_linea / denom_linea

                    if np.isfinite(alpha_cuadratico) and alpha_cuadratico > 0:
                        alpha_linea = float(alpha_cuadratico)
                        alpha_estimado = alpha_linea
            except Exception:
                alpha_linea = alpha_inicial
                alpha_estimado = None

        alpha, d, c1, c2, red, info, detalle = busqueda_wolfe(
            f, gradiente, x, d, alpha_linea,
            beta_wolfe, sigma_wolfe, rho, tipo_busqueda_linea
        )

        detalle["k"] = k
        detalle["alpha_estimado_FR"] = alpha_estimado
        detalles_wolfe.append(detalle)

        x_nuevo = x + alpha * d
        g_nuevo = evaluar_gradiente(gradiente, x_nuevo)

        denom = np.dot(g, g)
        beta_fr = 0.0 if abs(denom) < 1e-14 else float(np.dot(g_nuevo, g_nuevo) / denom)

        # Reinicio periódico: recomendado para FR no lineal con búsqueda aproximada.
        if (k + 1) % max(n, 1) == 0:
            beta_fr = 0.0

        d_nueva = -g_nuevo + beta_fr * d

        # Si la nueva dirección no es de descenso, se reinicia.
        if np.dot(d_nueva, g_nuevo) >= 0:
            d_nueva = -g_nuevo
            beta_fr = 0.0

        historial.append({
            "k": k,
            "x(k)": vector_a_texto(x),
            "f trabajo": fx,
            "∇f(xk)": vector_a_texto(g),
            "d(k)": vector_a_texto(d),
            "β_FR": beta_fr,
            "Alpha": alpha,
            "Reducciones α": red,
            "Wolfe 1 / Armijo": "Sí" if c1 else "No",
            "Wolfe 2 / Curvatura": "Sí" if c2 else "No",
            "Error ||∇f||": error
        })

        x, g, d = x_nuevo, g_nuevo, d_nueva
        trayectoria.append(x.copy())

    fx = evaluar_funcion(f, x)
    error = np.linalg.norm(g)

    return x, fx, max_iter, error, "Se alcanzó el máximo de iteraciones", historial, trayectoria, detalles_wolfe


def metodo_newton_raphson_optimizacion(f, gradiente, hessiana, x0, max_iter, tolerancia, alpha_inicial, beta_wolfe, sigma_wolfe, rho, tipo_busqueda_linea="Wolfe completo"):
    x = np.array(x0, dtype=float)
    historial, trayectoria, detalles_wolfe = [], [x.copy()], []
    for k in range(max_iter + 1):
        g  = evaluar_gradiente(gradiente, x)
        H  = evaluar_hessiana(hessiana, x)
        fx = evaluar_funcion(f, x)
        error = np.linalg.norm(g)
        if error < tolerancia:
            historial.append({"k": k, "x(k)": vector_a_texto(x), "f trabajo": fx,
                               "∇f(xk)": vector_a_texto(g), "d(k)": "-", "Estado Hessiana": "-",
                               "Alpha": "-", "Reducciones α": "-",
                               "Wolfe 1 / Armijo": "-", "Wolfe 2 / Curvatura": "-", "Error ||∇f||": error})
            return x, fx, k, error, "Norma del gradiente menor que la tolerancia", historial, trayectoria, detalles_wolfe
        if k == max_iter:
            break
        try:
            d = -np.linalg.solve(H, g)
            estado_h = "Hessiana invertible"
        except np.linalg.LinAlgError:
            d = -np.linalg.pinv(H).dot(g)
            estado_h = "Hessiana singular: se usó pseudoinversa"
        if np.dot(d, g) >= 0:
            d = -g
            estado_h += " | Dirección corregida a -gradiente"
        alpha, d, c1, c2, red, info, detalle = busqueda_wolfe(f, gradiente, x, d, alpha_inicial, beta_wolfe, sigma_wolfe, rho, tipo_busqueda_linea)
        detalle["k"] = k
        detalles_wolfe.append(detalle)
        historial.append({"k": k, "x(k)": vector_a_texto(x), "f trabajo": fx,
                           "∇f(xk)": vector_a_texto(g), "d(k)": vector_a_texto(d),
                           "Estado Hessiana": estado_h, "Alpha": alpha, "Reducciones α": red,
                           "Wolfe 1 / Armijo": "Sí" if c1 else "No",
                           "Wolfe 2 / Curvatura": "Sí" if c2 else "No", "Error ||∇f||": error})
        x = x + alpha * d
        trayectoria.append(x.copy())
    fx    = evaluar_funcion(f, x)
    g     = evaluar_gradiente(gradiente, x)
    error = np.linalg.norm(g)
    return x, fx, max_iter, error, "Se alcanzó el máximo de iteraciones", historial, trayectoria, detalles_wolfe


# =====================================================
# MÉTODOS DE RAÍCES
# =====================================================

def crear_funcion_una_variable(funcion_texto):
    variables, funcion_simbolica, texto_convertido = interpretar_funcion(funcion_texto, 1)
    x  = variables[0]
    derivada = sp.diff(funcion_simbolica, x)
    f  = sp.lambdify(x, funcion_simbolica, "numpy")
    df = sp.lambdify(x, derivada, "numpy")
    return x, funcion_simbolica, derivada, f, df, texto_convertido


def metodo_biseccion(f, a, b, max_iter, tolerancia):
    historial = []
    if float(f(a)) * float(f(b)) > 0:
        raise ValueError("Bisección requiere que f(a) y f(b) tengan signos opuestos.")
    x_anterior = None
    for k in range(1, max_iter + 1):
        xr  = (a + b) / 2
        fxr = float(f(xr))
        error = np.nan if x_anterior is None else (abs((xr - x_anterior) / xr) * 100 if xr != 0 else abs(xr - x_anterior))
        historial.append({"k": k, "a": a, "b": b, "xr": xr,
                           "f(a)": float(f(a)), "f(b)": float(f(b)), "f(xr)": fxr,
                           "Error relativo (%)": error})
        if abs(fxr) < tolerancia:
            return xr, fxr, k, error, "f(xr) menor que la tolerancia", historial
        if x_anterior is not None and abs(xr - x_anterior) < tolerancia:
            return xr, fxr, k, error, "Cambio entre iteraciones menor que la tolerancia", historial
        if float(f(a)) * fxr < 0:
            b = xr
        else:
            a = xr
        x_anterior = xr
    return xr, fxr, max_iter, error, "Se alcanzó el máximo de iteraciones", historial


def metodo_secante(f, x0, x1, max_iter, tolerancia):
    historial = []
    for k in range(1, max_iter + 1):
        f0 = float(f(x0)); f1 = float(f(x1))
        denom = f1 - f0
        if abs(denom) < 1e-14:
            raise ValueError("El denominador de la secante es casi cero.")
        x2    = x1 - f1 * (x1 - x0) / denom
        f2    = float(f(x2))
        error = abs(x2 - x1)
        historial.append({"k": k, "x(k-1)": x0, "x(k)": x1, "x(k+1)": x2,
                           "f(xk)": f1, "Error absoluto": error})
        if abs(f2) < tolerancia:
            return x2, f2, k, error, "f(x) menor que la tolerancia", historial
        if error < tolerancia:
            return x2, f2, k, error, "Cambio entre iteraciones menor que la tolerancia", historial
        x0, x1 = x1, x2
    return x2, f2, max_iter, error, "Se alcanzó el máximo de iteraciones", historial


def metodo_newton_raphson_raices(f, df, x0, max_iter, tolerancia):
    historial = []
    x = x0
    for k in range(1, max_iter + 1):
        fx  = float(f(x)); dfx = float(df(x))
        if abs(dfx) < 1e-14:
            raise ValueError("La derivada es casi cero. Newton-Raphson no puede continuar.")
        x_nuevo = x - fx / dfx
        error   = abs(x_nuevo - x)
        historial.append({"k": k, "x(k)": x, "f(xk)": fx, "f'(xk)": dfx,
                           "x(k+1)": x_nuevo, "Error absoluto": error})
        if abs(float(f(x_nuevo))) < tolerancia:
            return x_nuevo, float(f(x_nuevo)), k, error, "f(x) menor que la tolerancia", historial
        if error < tolerancia:
            return x_nuevo, float(f(x_nuevo)), k, error, "Cambio entre iteraciones menor que la tolerancia", historial
        x = x_nuevo
    return x, float(f(x)), max_iter, error, "Se alcanzó el máximo de iteraciones", historial


# =====================================================
# SERIES DE TAYLOR
# =====================================================

def calcular_taylor(funcion_texto, punto_a, orden):
    x, funcion_simbolica, derivada, f, df, texto_convertido = crear_funcion_una_variable(funcion_texto)
    polinomio = 0
    for n in range(orden + 1):
        der_n       = sp.diff(funcion_simbolica, x, n)
        val_der     = der_n.subs(x, punto_a)
        polinomio  += val_der / sp.factorial(n) * (x - punto_a) ** n
    polinomio  = sp.simplify(polinomio)
    f_original = sp.lambdify(x, funcion_simbolica, "numpy")
    f_taylor   = sp.lambdify(x, polinomio, "numpy")
    return x, funcion_simbolica, polinomio, f_original, f_taylor, texto_convertido


# =====================================================
# GRÁFICOS
# =====================================================

def graficar_convergencia(df_historial, columna_error):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df_historial["k"], df_historial[columna_error], marker="o", linewidth=2)
    ax.set_xlabel("Número de iteración"); ax.set_ylabel(columna_error)
    ax.set_title("Gráfico de convergencia"); ax.grid(True, alpha=0.3)
    return fig


def graficar_funcion_optimizacion_1d(f_original, f_trabajo, gradiente, trayectoria,
                                      x_opt, tipo_problema, detalle_wolfe, beta_wolfe, sigma_wolfe):
    """
    Gráfico 1D de la función con trayectoria, punto óptimo y zonas Wolfe/Armijo.

    Corrección:
    - x_plot_min y x_plot_max quedan definidos siempre antes de usarse.
    - El sombreado de Wolfe se recorta al dominio visible para evitar errores visuales.
    """
    xs_tray   = np.array([float(np.atleast_1d(p)[0]) for p in trayectoria])
    x_opt_val = float(np.atleast_1d(x_opt)[0])

    todos_x = np.append(xs_tray, x_opt_val)

    if detalle_wolfe is not None:
        try:
            xk_tmp = np.array(detalle_wolfe["xk"], dtype=float).flatten()
            dk_tmp = np.array(detalle_wolfe["dk"], dtype=float).flatten()
            alpha_max_tmp = max(
                [i["alpha"] for i in detalle_wolfe["intentos"]] +
                [detalle_wolfe["alpha_aceptado"], 1e-6]
            )
            alpha_grid_tmp = np.linspace(0, alpha_max_tmp * 1.20, 300)
            x_wolfe_tmp = xk_tmp[0] + alpha_grid_tmp * dk_tmp[0]
            todos_x = np.concatenate([todos_x, x_wolfe_tmp])
        except Exception:
            pass

    rango = max(abs(np.nanmax(todos_x) - np.nanmin(todos_x)), 1.0)
    margen = max(1.0, 0.5 * rango)

    x_plot_min = float(np.nanmin(todos_x) - margen)
    x_plot_max = float(np.nanmax(todos_x) + margen)

    xs     = np.linspace(x_plot_min, x_plot_max, 700)
    ys     = np.array([float(f_original(xi)) for xi in xs])
    y_tray = np.array([float(f_original(xi)) for xi in xs_tray])
    y_opt  = float(f_original(x_opt_val))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(xs, ys, linewidth=2.2, color="black", label="Función objetivo f(x)")

    if detalle_wolfe is not None:
        xk = np.array(detalle_wolfe["xk"], dtype=float).flatten()
        dk = np.array(detalle_wolfe["dk"], dtype=float).flatten()

        alpha_max  = max([i["alpha"] for i in detalle_wolfe["intentos"]] + [detalle_wolfe["alpha_aceptado"], 1e-6])
        alpha_grid = np.linspace(0, alpha_max * 1.20, 700)

        we = evaluar_condiciones_wolfe_en_grid(
            f_trabajo, gradiente, xk, dk, alpha_grid, beta_wolfe, sigma_wolfe
        )

        x_grid = xk[0] + alpha_grid * dk[0]
        mw1 = we["cumple_1"].copy()
        mw2 = we["cumple_2"].copy()

        orden_idx = np.argsort(x_grid)
        x_grid = x_grid[orden_idx]
        mw1 = mw1[orden_idx]
        mw2 = mw2[orden_idx]

        ymn, ymx = np.nanmin(ys), np.nanmax(ys)
        dentro = (x_grid >= x_plot_min) & (x_grid <= x_plot_max)

        ax.fill_between(
            x_grid, ymn, ymx,
            where=(mw1 & dentro),
            color="tab:blue",
            alpha=0.15,
            label="Zona Wolfe 1 / Armijo"
        )

        ax.fill_between(
            x_grid, ymn, ymx,
            where=(mw2 & dentro),
            color="tab:orange",
            alpha=0.18,
            label="Zona Wolfe 2 / Curvatura"
        )

        ax.fill_between(
            x_grid, ymn, ymx,
            where=(mw1 & mw2 & dentro),
            color="tab:green",
            alpha=0.16,
            label="Zona cumple ambas condiciones"
        )

        xa = float(xk[0])
        ya = float(f_original(xa))

        xp = float(xk[0] + detalle_wolfe["alpha_aceptado"] * dk[0])
        yp = float(f_original(xp))

        ax.scatter([xa], [ya], s=90, color="tab:green", label=r"Punto actual $x_k$", zorder=6)
        ax.scatter([xp], [yp], s=90, color="tab:orange", label=r"$x_k+\alpha d_k$", zorder=6)
        ax.annotate(
            "",
            xy=(xp, yp),
            xytext=(xa, ya),
            arrowprops=dict(arrowstyle="->", color="tab:orange", lw=2)
        )

    ax.plot(xs_tray, y_tray, marker="o", linewidth=1.6, color="gray", label="Trayectoria", zorder=5)
    ax.scatter([xs_tray[0]], [y_tray[0]], s=110, marker="s", color="tab:purple", label="Punto inicial", zorder=7)

    etq = "Mínimo encontrado" if tipo_problema == "Minimizar" else "Máximo encontrado"
    ax.scatter(
        [x_opt_val], [y_opt],
        s=220,
        marker="*",
        color="red",
        edgecolors="black",
        linewidths=0.8,
        label=etq,
        zorder=8
    )

    ax.set_xlim(x_plot_min, x_plot_max)
    ax.set_title("Gráfico de la función con zonas Wolfe y punto óptimo")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    return fig


def crear_line_segments_por_mascara(puntos, mascara):
    return [[puntos[i], puntos[i+1]] for i in range(len(puntos)-1) if mascara[i] and mascara[i+1]]


def graficar_contorno_con_wolfe(f_original, f_trabajo, gradiente, trayectoria, x_opt,
                                 tipo_problema, detalle_wolfe, beta_wolfe, sigma_wolfe):
    trayectoria = np.array(trayectoria)
    # FIX 4: si solo hay 1 punto la trayectoria es 1D, shape[1] lanza IndexError
    if trayectoria.ndim < 2 or trayectoria.shape[1] != 2:
        return None
    puntos_base = trayectoria.copy()
    if detalle_wolfe is not None:
        xk = np.array(detalle_wolfe["xk"], dtype=float).flatten()
        dk = np.array(detalle_wolfe["dk"], dtype=float).flatten()
        alpha_max  = max([i["alpha"] for i in detalle_wolfe["intentos"]] + [detalle_wolfe["alpha_aceptado"], 1e-6])
        alpha_grid = np.linspace(0, alpha_max * 1.20, 500)
        pw = xk.reshape(1,-1) + alpha_grid.reshape(-1,1) * dk.reshape(1,-1)
        puntos_base = np.vstack([puntos_base, pw, np.array(x_opt).reshape(1,-1)])
    xv, yv = puntos_base[:,0], puntos_base[:,1]
    mx = max(1, (max(xv)-min(xv))*0.5); my = max(1, (max(yv)-min(yv))*0.5)
    X, Y = np.meshgrid(np.linspace(min(xv)-mx, max(xv)+mx, 160),
                       np.linspace(min(yv)-my, max(yv)+my, 160))
    try:
        Z = f_original(X, Y)
    except Exception:
        return None
    fig, ax = plt.subplots(figsize=(8, 6))
    c = ax.contour(X, Y, Z, levels=35, linewidths=0.8); ax.clabel(c, inline=True, fontsize=7)
    if detalle_wolfe is not None:
        xk = np.array(detalle_wolfe["xk"], dtype=float).flatten()
        dk = np.array(detalle_wolfe["dk"], dtype=float).flatten()
        alpha_max  = max([i["alpha"] for i in detalle_wolfe["intentos"]] + [detalle_wolfe["alpha_aceptado"], 1e-6])
        alpha_grid = np.linspace(0, alpha_max * 1.20, 500)
        we = evaluar_condiciones_wolfe_en_grid(f_trabajo, gradiente, xk, dk, alpha_grid, beta_wolfe, sigma_wolfe)
        pl = xk.reshape(1,-1) + alpha_grid.reshape(-1,1) * dk.reshape(1,-1)
        ambas = we["cumple_1"] & we["cumple_2"]
        s1 = crear_line_segments_por_mascara(pl, we["cumple_1"])
        s2 = crear_line_segments_por_mascara(pl, we["cumple_2"])
        s3 = crear_line_segments_por_mascara(pl, ambas)
        if s1: ax.add_collection(LineCollection(s1, colors="tab:blue",   linewidths=8, alpha=0.25, label="Wolfe 1 / Armijo"))
        if s2: ax.add_collection(LineCollection(s2, colors="tab:orange", linewidths=5, alpha=0.65, label="Wolfe 2 / Curvatura"))
        if s3: ax.add_collection(LineCollection(s3, colors="tab:green", linewidths=3, alpha=0.95, label="Ambas condiciones"))
        pa = xk + detalle_wolfe["alpha_aceptado"] * dk
        ax.scatter([xk[0]], [xk[1]], s=100, color="tab:green",  label=r"$x_k$",          zorder=7)
        ax.scatter([pa[0]], [pa[1]], s=110, color="tab:orange", label=r"$x_k+\alpha d_k$",zorder=7)
        ax.annotate("", xy=(pa[0],pa[1]), xytext=(xk[0],xk[1]), arrowprops=dict(arrowstyle="->", color="tab:orange", lw=2.5))
    ax.plot(trayectoria[:,0], trayectoria[:,1], marker="o", linewidth=2, color="gray", label="Trayectoria", zorder=5)
    ax.scatter(trayectoria[0,0], trayectoria[0,1], marker="s", s=100, color="tab:purple", label="Punto inicial", zorder=7)
    x_opt = np.array(x_opt, dtype=float).flatten()
    etq = "Mínimo encontrado" if tipo_problema == "Minimizar" else "Máximo encontrado"
    ax.scatter(x_opt[0], x_opt[1], marker="*", s=240, color="red", edgecolors="black", linewidths=0.8, label=etq, zorder=8)
    ax.set_xlabel("x1"); ax.set_ylabel("x2")
    ax.set_title("Curvas de nivel con trayectoria, zonas Wolfe y punto óptimo")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    return fig


def graficar_wolfe_unificado(f, gradiente, detalle, beta_wolfe, sigma_wolfe):
    """
    Gráfico de Armijo/Wolfe para búsqueda de línea.

    Correcciones:
    - En modo Armijo solo muestra la primera condición.
    - En modo Wolfe completo muestra Armijo + curvatura.
    - El eje derecho de phi'(alpha) queda fijado explícitamente para evitar
      desplazamientos visuales de la zona naranja.
    """

    xk = np.array(detalle["xk"], dtype=float).flatten()
    dk = np.array(detalle["dk"], dtype=float).flatten()
    tipo_busqueda = detalle.get("tipo_busqueda_linea", "Wolfe completo")

    alphas_intentos = [i["alpha"] for i in detalle["intentos"]]
    alpha_aceptado = float(detalle["alpha_aceptado"])
    alpha_max = max(alphas_intentos + [alpha_aceptado, 1e-6])
    alpha_grid = np.linspace(0, alpha_max * 1.25, 600)

    we = evaluar_condiciones_wolfe_en_grid(
        f=f,
        gradiente=gradiente,
        xk=xk,
        dk=dk,
        alpha_grid=alpha_grid,
        beta_wolfe=beta_wolfe,
        sigma_wolfe=sigma_wolfe
    )

    phi_intentos = [i["phi(alpha)"] for i in detalle["intentos"]]
    derivadas_intentos = [i["phi'(alpha)"] for i in detalle["intentos"]]

    # =====================================================
    # CASO 1: ARMIJO
    # =====================================================
    if tipo_busqueda == "Armijo":
        fig, ax = plt.subplots(figsize=(9, 5))

        ax.plot(
            alpha_grid,
            we["phi"],
            linewidth=2.3,
            color="black",
            label=r"$\phi(\alpha)=f(x_k+\alpha d_k)$"
        )

        ax.plot(
            alpha_grid,
            we["armijo"],
            linestyle="--",
            linewidth=2.1,
            color="tab:blue",
            label=r"Recta de Armijo: $\phi(0)+c_1\alpha\phi'(0)$"
        )

        ax.fill_between(
            alpha_grid,
            we["phi"],
            we["armijo"],
            where=we["cumple_1"],
            color="tab:blue",
            alpha=0.22,
            label="Zona aceptable por Armijo"
        )

        ax.scatter(
            alphas_intentos,
            phi_intentos,
            color="black",
            s=48,
            zorder=5,
            label=r"$\alpha$ probados"
        )

        ax.axvline(
            alpha_aceptado,
            linestyle=":",
            linewidth=2.8,
            color="green",
            label=fr"$\alpha$ aceptado = {alpha_aceptado:.4e}"
        )

        phi_aceptado = evaluar_funcion(f, xk + alpha_aceptado * dk)

        ax.scatter(
            [alpha_aceptado],
            [phi_aceptado],
            s=120,
            marker="*",
            color="green",
            edgecolors="black",
            linewidths=0.7,
            zorder=7,
            label="Punto aceptado"
        )

        ax.set_title("Gráfico de la condición de Armijo")
        ax.set_xlabel(r"$\alpha$")
        ax.set_ylabel(r"$\phi(\alpha)$")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        return fig

    # =====================================================
    # CASO 2: WOLFE COMPLETO
    # =====================================================
    fig, ax1 = plt.subplots(figsize=(9, 5))

    ax1.plot(
        alpha_grid,
        we["phi"],
        linewidth=2.3,
        color="black",
        label=r"$\phi(\alpha)$"
    )

    ax1.plot(
        alpha_grid,
        we["armijo"],
        linestyle="--",
        linewidth=2.1,
        color="tab:blue",
        label=r"Recta de Armijo"
    )

    ax1.fill_between(
        alpha_grid,
        we["phi"],
        we["armijo"],
        where=we["cumple_1"],
        color="tab:blue",
        alpha=0.18,
        label="Zona Wolfe 1 / Armijo"
    )

    ambas = we["cumple_1"] & we["cumple_2"]
    etiqueta_ambas = False

    for i in range(len(alpha_grid) - 1):
        if ambas[i] and ambas[i + 1]:
            ax1.axvspan(
                alpha_grid[i],
                alpha_grid[i + 1],
                color="tab:green",
                alpha=0.13,
                label="Zona cumple ambas condiciones" if not etiqueta_ambas else None
            )
            etiqueta_ambas = True

    ax1.scatter(
        alphas_intentos,
        phi_intentos,
        color="black",
        s=45,
        label=r"$\alpha$ probados en $\phi(\alpha)$",
        zorder=5
    )

    ax1.axvline(
        alpha_aceptado,
        linestyle=":",
        linewidth=2.8,
        color="green",
        label=fr"$\alpha$ aceptado = {alpha_aceptado:.4e}"
    )

    phi_aceptado = evaluar_funcion(f, xk + alpha_aceptado * dk)

    ax1.scatter(
        [alpha_aceptado],
        [phi_aceptado],
        s=125,
        marker="*",
        color="green",
        edgecolors="black",
        linewidths=0.7,
        zorder=7,
        label="Punto aceptado"
    )

    ax1.set_xlabel(r"$\alpha$")
    ax1.set_ylabel(r"$\phi(\alpha)$", color="black")
    ax1.tick_params(axis="y", labelcolor="black")
    ax1.grid(True, alpha=0.3)

    # Eje derecho: derivada phi'(alpha)
    ax2 = ax1.twinx()

    ax2.plot(
        alpha_grid,
        we["derivada"],
        linewidth=2.1,
        color="tab:orange",
        label=r"$\phi'(\alpha)$"
    )

    ax2.axhline(
        we["sigma_phi0_prime"],
        linestyle="--",
        linewidth=2,
        color="tab:orange",
        label=r"$c_2\phi'(0)$"
    )

    ax2.fill_between(
        alpha_grid,
        we["derivada"],
        we["sigma_phi0_prime"],
        where=we["cumple_2"],
        color="tab:orange",
        alpha=0.16,
        label="Zona Wolfe 2 / Curvatura"
    )

    ax2.scatter(
        alphas_intentos,
        derivadas_intentos,
        color="tab:orange",
        edgecolors="black",
        s=42,
        label=r"$\alpha$ probados en $\phi'(\alpha)$",
        zorder=5
    )

    # Corrección importante: fijar límites del eje derecho.
    vals_der = np.concatenate([
        np.array(we["derivada"], dtype=float).flatten(),
        np.array([we["sigma_phi0_prime"]], dtype=float),
        np.array(derivadas_intentos, dtype=float).flatten()
    ])

    vals_der = vals_der[np.isfinite(vals_der)]

    if len(vals_der) > 0:
        der_min = float(np.min(vals_der))
        der_max = float(np.max(vals_der))
        if abs(der_max - der_min) < 1e-12:
            margen_der = max(1.0, abs(der_max) * 0.1)
        else:
            margen_der = 0.12 * abs(der_max - der_min)

        ax2.set_ylim(der_min - margen_der, der_max + margen_der)

    ax2.set_ylabel(r"$\phi'(\alpha)$", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    l1, e1 = ax1.get_legend_handles_labels()
    l2, e2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, e1 + e2, fontsize=8, loc="best")

    ax1.set_title("Gráfico de las condiciones de Wolfe")
    fig.tight_layout()
    return fig


def graficar_funcion_una_variable(f, x_min, x_max, punto=None, etiqueta_punto="Punto"):
    xs = np.linspace(x_min, x_max, 400); ys = f(xs)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs, ys, linewidth=2, label="f(x)"); ax.axhline(0, linewidth=1, color="gray")
    if punto is not None:
        ax.scatter([punto], [f(punto)], s=90, label=etiqueta_punto, color="red")
    ax.set_xlabel("x"); ax.set_ylabel("f(x)"); ax.set_title("Gráfico de la función")
    ax.grid(True, alpha=0.3); ax.legend()
    return fig


def graficar_taylor(f_original, f_taylor, x_min, x_max, punto_a):
    xs = np.linspace(x_min, x_max, 400)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs, f_original(xs), linewidth=2, label="Función original")
    ax.plot(xs, f_taylor(xs),   linestyle="--", linewidth=2, label="Polinomio de Taylor")
    ax.axvline(punto_a, linestyle=":", label="Punto de expansión")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_title("Aproximación por Series de Taylor")
    ax.grid(True, alpha=0.3); ax.legend()
    return fig


# =====================================================
# CÁLCULO DEL GRADIENTE — SECCIÓN FIJA Y PASO A PASO
# =====================================================

def render_gradiente_fijo(datos, historial, trayectoria):
    variables = datos["variables"]
    grad_sim  = datos["gradiente_simbolico"]

    st.subheader("∇ Cálculo del Gradiente")
    st.markdown("**Fórmula general del gradiente** (derivadas parciales simbólicas):")
    for var, expr in zip(variables, grad_sim):
        st.latex(r"\frac{\partial f}{\partial " + sp.latex(var) + r"} = " + sp.latex(expr))

    st.markdown("**Evaluación numérica** ∇f(x(k)) por iteración:")
    filas_grad = []
    for fila in historial:
        k_idx = fila["k"]
        fila_nueva = {"k": k_idx, "x(k)": fila["x(k)"]}
        if k_idx < len(trayectoria):
            xk    = np.array(trayectoria[k_idx], dtype=float).flatten()
            g_vals = evaluar_gradiente(datos["gradiente"], xk)
            for var, gv in zip(variables, g_vals):
                fila_nueva[f"∂f/∂{var}"] = f"{gv:.6e}"
            fila_nueva["‖∇f‖"] = f"{np.linalg.norm(g_vals):.6e}"
        filas_grad.append(fila_nueva)
    st.dataframe(pd.DataFrame(filas_grad), use_container_width=True)


def render_gradiente_paso(datos, xk_vec, k):
    variables = datos["variables"]
    grad_sim  = datos["gradiente_simbolico"]
    xk        = np.array(xk_vec, dtype=float).flatten()
    g_vals    = evaluar_gradiente(datos["gradiente"], xk)

    st.markdown("**Cálculo del gradiente en esta iteración:**")
    for var, expr, gv in zip(variables, grad_sim, g_vals):
        subs_dict  = {variables[j]: float(xk[j]) for j in range(len(variables))}
        expr_sust  = expr.subs(subs_dict)
        latex_line = (
            r"\frac{\partial f}{\partial " + sp.latex(var) + r"} = "
            + sp.latex(expr)
            + r" \;\Big|_{x^{(k)}} = "
            + sp.latex(expr_sust)
            + r" = "
            + f"{gv:.6f}"
        )
        st.latex(latex_line)
    st.latex(r"\|\nabla f\| = " + f"{np.linalg.norm(g_vals):.6e}")




# =====================================================
# GRÁFICOS INTERACTIVOS PLOTLY
# =====================================================

def graficar_funcion_1d_interactiva(f_original, trayectoria, x_opt, tipo_problema):
    """
    Gráfico interactivo para funciones de una variable.
    Permite zoom, desplazamiento y lectura de coordenadas.
    """
    if not PLOTLY_DISPONIBLE:
        return None

    trayectoria = np.array(trayectoria, dtype=float)
    xs_tray = np.array([float(np.atleast_1d(p)[0]) for p in trayectoria])
    x_opt_val = float(np.atleast_1d(x_opt)[0])

    x_min_base = min(float(np.min(xs_tray)), x_opt_val)
    x_max_base = max(float(np.max(xs_tray)), x_opt_val)
    rango = max(x_max_base - x_min_base, 1.0)
    margen = max(1.0, 0.45 * rango)

    x_min = x_min_base - margen
    x_max = x_max_base + margen

    xs = np.linspace(x_min, x_max, 900)
    ys = np.array([float(f_original(x)) for x in xs])

    y_tray = np.array([float(f_original(xi)) for xi in xs_tray])
    y_opt = float(f_original(x_opt_val))

    etiqueta_opt = "Mínimo encontrado" if tipo_problema == "Minimizar" else "Máximo encontrado"

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=xs,
        y=ys,
        mode="lines",
        name="Función objetivo f(x)",
        line=dict(width=3),
        hovertemplate="x=%{x:.6f}<br>f(x)=%{y:.6e}<extra></extra>"
    ))

    fig.add_trace(go.Scatter(
        x=xs_tray,
        y=y_tray,
        mode="lines+markers",
        name="Trayectoria del método",
        line=dict(width=3),
        marker=dict(size=8),
        hovertemplate="x=%{x:.6f}<br>f(x)=%{y:.6e}<extra>Trayectoria</extra>"
    ))

    fig.add_trace(go.Scatter(
        x=[xs_tray[0]],
        y=[y_tray[0]],
        mode="markers",
        marker=dict(size=13, symbol="square"),
        name="Punto inicial",
        hovertemplate="x0=%{x:.6f}<br>f(x0)=%{y:.6e}<extra></extra>"
    ))

    fig.add_trace(go.Scatter(
        x=[x_opt_val],
        y=[y_opt],
        mode="markers",
        marker=dict(size=18, symbol="star"),
        name=etiqueta_opt,
        hovertemplate="x*=%{x:.6f}<br>f(x*)=%{y:.6e}<extra></extra>"
    ))

    fig.update_layout(
        title="Gráfico interactivo de la función",
        xaxis_title="x",
        yaxis_title="f(x)",
        hovermode="closest",
        height=520,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )

    return fig


def graficar_contorno_interactivo(f_original, trayectoria, x_opt, tipo_problema):
    """
    Mapa de contorno interactivo para funciones de dos variables.
    Es el gráfico más recomendable para optimización 2D porque muestra la forma
    de la función y la trayectoria del algoritmo.
    """
    if not PLOTLY_DISPONIBLE:
        return None

    trayectoria = np.array(trayectoria, dtype=float)

    if trayectoria.ndim < 2 or trayectoria.shape[1] != 2:
        return None

    x_opt = np.array(x_opt, dtype=float).flatten()

    puntos = np.vstack([trayectoria, x_opt.reshape(1, -1)])

    x_vals = puntos[:, 0]
    y_vals = puntos[:, 1]

    margen_x = max(1.5, (np.max(x_vals) - np.min(x_vals)) * 0.65)
    margen_y = max(1.5, (np.max(y_vals) - np.min(y_vals)) * 0.65)

    x_min = np.min(x_vals) - margen_x
    x_max = np.max(x_vals) + margen_x
    y_min = np.min(y_vals) - margen_y
    y_max = np.max(y_vals) + margen_y

    x_grid = np.linspace(x_min, x_max, 220)
    y_grid = np.linspace(y_min, y_max, 220)
    X, Y = np.meshgrid(x_grid, y_grid)

    try:
        Z = f_original(X, Y)
        Z = np.array(Z, dtype=float)
    except Exception:
        return None

    etiqueta_opt = "Mínimo encontrado" if tipo_problema == "Minimizar" else "Máximo encontrado"

    z_tray = np.array([float(f_original(p[0], p[1])) for p in trayectoria])
    z_opt = float(f_original(x_opt[0], x_opt[1]))

    fig = go.Figure()

    fig.add_trace(go.Contour(
        x=x_grid,
        y=y_grid,
        z=Z,
        colorscale="Blues",
        contours=dict(showlabels=True, coloring="heatmap"),
        opacity=0.78,
        colorbar=dict(title="f(x1,x2)"),
        name="Curvas de nivel",
        hovertemplate="x1=%{x:.5f}<br>x2=%{y:.5f}<br>f=%{z:.6e}<extra></extra>"
    ))

    fig.add_trace(go.Scatter(
        x=trayectoria[:, 0],
        y=trayectoria[:, 1],
        mode="lines+markers",
        name="Trayectoria del método",
        line=dict(width=4),
        marker=dict(size=7),
        customdata=z_tray,
        hovertemplate="x1=%{x:.6f}<br>x2=%{y:.6f}<br>f=%{customdata:.6e}<extra>Trayectoria</extra>"
    ))

    fig.add_trace(go.Scatter(
        x=[trayectoria[0, 0]],
        y=[trayectoria[0, 1]],
        mode="markers",
        marker=dict(size=13, symbol="square"),
        name="Punto inicial",
        customdata=[z_tray[0]],
        hovertemplate="x1=%{x:.6f}<br>x2=%{y:.6f}<br>f=%{customdata:.6e}<extra>Inicio</extra>"
    ))

    fig.add_trace(go.Scatter(
        x=[x_opt[0]],
        y=[x_opt[1]],
        mode="markers",
        marker=dict(size=18, symbol="star"),
        name=etiqueta_opt,
        customdata=[z_opt],
        hovertemplate="x1=%{x:.6f}<br>x2=%{y:.6f}<br>f=%{customdata:.6e}<extra>Óptimo</extra>"
    ))

    fig.update_layout(
        title="Mapa de contorno interactivo de la función",
        xaxis_title="x1",
        yaxis_title="x2",
        hovermode="closest",
        height=620,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )

    return fig


def graficar_superficie_3d_interactiva(f_original, trayectoria, x_opt, tipo_problema):
    """
    Superficie 3D interactiva para funciones de dos variables.
    Permite rotar, hacer zoom y observar la trayectoria sobre la superficie.
    """
    if not PLOTLY_DISPONIBLE:
        return None

    trayectoria = np.array(trayectoria, dtype=float)

    if trayectoria.ndim < 2 or trayectoria.shape[1] != 2:
        return None

    x_opt = np.array(x_opt, dtype=float).flatten()

    puntos = np.vstack([trayectoria, x_opt.reshape(1, -1)])

    x_vals = puntos[:, 0]
    y_vals = puntos[:, 1]

    margen_x = max(1.5, (np.max(x_vals) - np.min(x_vals)) * 0.65)
    margen_y = max(1.5, (np.max(y_vals) - np.min(y_vals)) * 0.65)

    x_min = np.min(x_vals) - margen_x
    x_max = np.max(x_vals) + margen_x
    y_min = np.min(y_vals) - margen_y
    y_max = np.max(y_vals) + margen_y

    x_grid = np.linspace(x_min, x_max, 140)
    y_grid = np.linspace(y_min, y_max, 140)
    X, Y = np.meshgrid(x_grid, y_grid)

    try:
        Z = f_original(X, Y)
        Z = np.array(Z, dtype=float)
    except Exception:
        return None

    z_tray = np.array([float(f_original(p[0], p[1])) for p in trayectoria])
    z_opt = float(f_original(x_opt[0], x_opt[1]))

    etiqueta_opt = "Mínimo encontrado" if tipo_problema == "Minimizar" else "Máximo encontrado"

    fig = go.Figure()

    fig.add_trace(go.Surface(
        x=X,
        y=Y,
        z=Z,
        colorscale="Blues",
        opacity=0.82,
        name="Superficie f(x1,x2)",
        showscale=True,
        colorbar=dict(title="f")
    ))

    fig.add_trace(go.Scatter3d(
        x=trayectoria[:, 0],
        y=trayectoria[:, 1],
        z=z_tray,
        mode="lines+markers",
        name="Trayectoria del método",
        line=dict(width=6),
        marker=dict(size=4),
        hovertemplate="x1=%{x:.6f}<br>x2=%{y:.6f}<br>f=%{z:.6e}<extra>Trayectoria</extra>"
    ))

    fig.add_trace(go.Scatter3d(
        x=[trayectoria[0, 0]],
        y=[trayectoria[0, 1]],
        z=[z_tray[0]],
        mode="markers",
        marker=dict(size=7, symbol="square"),
        name="Punto inicial",
        hovertemplate="x1=%{x:.6f}<br>x2=%{y:.6f}<br>f=%{z:.6e}<extra>Inicio</extra>"
    ))

    fig.add_trace(go.Scatter3d(
        x=[x_opt[0]],
        y=[x_opt[1]],
        z=[z_opt],
        mode="markers",
        marker=dict(size=8, symbol="diamond"),
        name=etiqueta_opt,
        hovertemplate="x1=%{x:.6f}<br>x2=%{y:.6f}<br>f=%{z:.6e}<extra>Óptimo</extra>"
    ))

    fig.update_layout(
        title="Superficie 3D interactiva de la función",
        height=680,
        template="plotly_white",
        scene=dict(
            xaxis_title="x1",
            yaxis_title="x2",
            zaxis_title="f(x1,x2)"
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )

    return fig


def render_graficos_interactivos_funcion(datos, trayectoria, x_opt, tipo_problema, numero_variables):
    """
    Regla de visualización:
    - n = 1: gráfico interactivo de la función.
    - n = 2: mapa de contorno interactivo y superficie 3D.
    - n >= 3: no se grafica la función completa; se explica la limitación.
    """
    st.subheader("Gráficos interactivos de la función")

    if not PLOTLY_DISPONIBLE:
        st.warning("Para usar gráficos interactivos instala Plotly con: py -m pip install plotly")
        return

    if numero_variables == 1:
        fig = graficar_funcion_1d_interactiva(
            datos["f_original"],
            trayectoria,
            x_opt,
            tipo_problema
        )

        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No fue posible generar el gráfico interactivo 1D.")

    elif numero_variables == 2:
        tab_contorno, tab_3d = st.tabs([
            "Mapa de contorno interactivo",
            "Superficie 3D interactiva"
        ])

        with tab_contorno:
            st.caption("Puede hacer zoom, mover el gráfico y pasar el mouse sobre la trayectoria para ver valores.")
            fig_contorno = graficar_contorno_interactivo(
                datos["f_original"],
                trayectoria,
                x_opt,
                tipo_problema
            )

            if fig_contorno is not None:
                st.plotly_chart(fig_contorno, use_container_width=True)
            else:
                st.warning("No fue posible generar el mapa de contorno interactivo.")

        with tab_3d:
            st.caption("Puede rotar, acercar y mover la superficie 3D con el mouse.")
            fig_3d = graficar_superficie_3d_interactiva(
                datos["f_original"],
                trayectoria,
                x_opt,
                tipo_problema
            )

            if fig_3d is not None:
                st.plotly_chart(fig_3d, use_container_width=True)
            else:
                st.warning("No fue posible generar la superficie 3D interactiva.")

    else:
        st.info(
            "La función tiene tres o más variables, por lo que no puede graficarse completamente "
            "en un plano 2D o una superficie 3D. En este caso se recomienda usar la tabla de iteraciones, "
            "el gráfico de convergencia y el error final. Para visualizarla, se podrían crear cortes fijando "
            "algunas variables."
        )

# =====================================================
# PASO A PASO — OPTIMIZACIÓN
# =====================================================

def render_paso_a_paso_opt(historial, trayectoria, datos, tipo_problema,
                           beta_wolfe, sigma_wolfe, numero_variables, detalles_wolfe=None):
    total = len(historial)
    if total == 0:
        st.info("No hay iteraciones para mostrar.")
        return

    if detalles_wolfe is None:
        detalles_wolfe = []

    st.markdown("---")
    st.subheader("🔢 Paso a paso")

    if "opt_slider" not in st.session_state:
        st.session_state.opt_slider = 0

    st.session_state.opt_slider = int(np.clip(st.session_state.opt_slider, 0, total - 1))

    col_prev, col_slider, col_next = st.columns([1, 6, 1])

    with col_prev:
        if st.button(
            "◀ Anterior",
            key="opt_prev",
            disabled=(st.session_state.opt_slider == 0 or total <= 1)
        ):
            st.session_state.opt_slider -= 1
            st.rerun()

    with col_next:
        if st.button(
            "Siguiente ▶",
            key="opt_next",
            disabled=(st.session_state.opt_slider >= total - 1 or total <= 1)
        ):
            st.session_state.opt_slider += 1
            st.rerun()

    with col_slider:
        if total > 1:
            st.slider("Iteración", min_value=0, max_value=total - 1, key="opt_slider")
        else:
            st.info("Solo hay una iteración disponible para mostrar.")
            st.session_state.opt_slider = 0

    paso = st.session_state.opt_slider
    fila = historial[paso]
    k_idx = int(fila["k"])

    st.markdown(f"#### Iteración k = {fila['k']}  ({paso + 1} / {total})")

    ci1, ci2, ci3, ci4 = st.columns(4)
    with ci1:
        st.metric("x(k)", fila["x(k)"])
    with ci2:
        try:
            st.metric("f(x(k))", f"{float(fila['f trabajo']):.6f}")
        except Exception:
            st.metric("f(x(k))", str(fila["f trabajo"]))
    with ci3:
        try:
            st.metric("‖∇f‖", f"{float(fila['Error ||∇f||']):.4e}")
        except Exception:
            st.metric("‖∇f‖", str(fila["Error ||∇f||"]))
    with ci4:
        av = fila.get("Alpha", "-")
        try:
            st.metric("α", f"{float(av):.4e}")
        except Exception:
            st.metric("α", str(av))

    # Gradiente detallado
    if k_idx < len(trayectoria):
        xk_paso = np.array(trayectoria[k_idx], dtype=float).flatten()
        with st.expander(f"📐 Ver cálculo detallado del gradiente — iteración k={fila['k']}", expanded=False):
            render_gradiente_paso(datos, xk_paso, k_idx)

    # Tabla acumulativa
    st.markdown("**Historial acumulado hasta esta iteración:**")
    df_acum = pd.DataFrame(historial[:paso + 1])
    cols_sci = ["f trabajo", "Alpha", "β_FR", "Error ||∇f||"]
    st.dataframe(preparar_dataframe_display(df_acum, cols_sci, 4), use_container_width=True)

    # Trayectoria acumulada hasta el paso actual.
    # Usamos ejes FIJOS calculados con la trayectoria completa para que el usuario vea avance real,
    # y no solo cambios de rango entre iteraciones.
    tray_paso = trayectoria[:paso + 2] if paso + 2 <= len(trayectoria) else trayectoria
    tray_full = np.array(trayectoria, dtype=float)
    tray_arr = np.array(tray_paso, dtype=float)

    if numero_variables == 1:
        st.markdown("**Gráfico actualizado con ejes fijos:**")

        xs_full = np.array([float(np.atleast_1d(p)[0]) for p in trayectoria])
        xs_paso = np.array([float(np.atleast_1d(p)[0]) for p in tray_paso])

        x_min_full = float(np.min(xs_full))
        x_max_full = float(np.max(xs_full))
        rango = max(x_max_full - x_min_full, 1.0)
        margen = max(1.0, 0.35 * rango)

        x_plot_min = x_min_full - margen
        x_plot_max = x_max_full + margen

        xs = np.linspace(x_plot_min, x_plot_max, 700)
        ys = np.array([float(datos["f_original"](xi)) for xi in xs])
        y_paso = np.array([float(datos["f_original"](xi)) for xi in xs_paso])

        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        ax.plot(xs, ys, linewidth=2.2, color="black", label="f(x)")

        # Trayectoria completa en gris claro para referencia
        y_full = np.array([float(datos["f_original"](xi)) for xi in xs_full])
        ax.plot(xs_full, y_full, marker="o", linewidth=1.2, color="lightgray",
                label="Trayectoria completa", zorder=2)

        # Trayectoria acumulada hasta k
        ax.plot(xs_paso, y_paso, marker="o", linewidth=2.2, color="tab:blue",
                label="Avance hasta esta iteración", zorder=4)

        ax.scatter([xs_full[0]], [y_full[0]], s=110, marker="s",
                   color="tab:purple", label="Punto inicial", zorder=6)

        ax.scatter([xs_full[-1]], [y_full[-1]], s=180, marker="*",
                   color="red", edgecolors="black", linewidths=0.7,
                   label="Óptimo final aproximado", zorder=7)

        ax.scatter([xs_paso[-1]], [y_paso[-1]], s=140, marker="o",
                   color="tab:green", edgecolors="black", linewidths=0.8,
                   label=f"Punto actual k={fila['k']}", zorder=8)

        if len(xs_paso) >= 2:
            ax.annotate(
                "",
                xy=(xs_paso[-1], y_paso[-1]),
                xytext=(xs_paso[-2], y_paso[-2]),
                arrowprops=dict(arrowstyle="->", color="tab:green", lw=2.2)
            )

        ax.set_xlim(x_plot_min, x_plot_max)
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.set_title(f"Avance del método — Iteración k = {fila['k']}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        st.pyplot(fig)
        plt.close(fig)

    elif numero_variables == 2:
        st.markdown("**Gráfico actualizado con ejes fijos (curvas de nivel):**")

        if tray_full.ndim < 2 or tray_full.shape[1] != 2:
            st.info("No se pudo generar el gráfico de contorno.")
            return

        xv_full = tray_full[:, 0]
        yv_full = tray_full[:, 1]

        mx = max(1.5, (float(np.max(xv_full)) - float(np.min(xv_full))) * 0.55)
        my = max(1.5, (float(np.max(yv_full)) - float(np.min(yv_full))) * 0.55)

        x_min = float(np.min(xv_full)) - mx
        x_max = float(np.max(xv_full)) + mx
        y_min = float(np.min(yv_full)) - my
        y_max = float(np.max(yv_full)) + my

        X, Y = np.meshgrid(
            np.linspace(x_min, x_max, 150),
            np.linspace(y_min, y_max, 150)
        )

        try:
            Z = datos["f_original"](X, Y)
            fig, ax = plt.subplots(figsize=(7.5, 6.4))

            c = ax.contour(X, Y, Z, levels=32, linewidths=0.8)
            ax.clabel(c, inline=True, fontsize=7)

            # Trayectoria completa tenue
            ax.plot(tray_full[:, 0], tray_full[:, 1], marker="o", markersize=3,
                    linewidth=1.2, color="lightgray", label="Trayectoria completa", zorder=2)

            # Trayectoria acumulada
            ax.plot(tray_arr[:, 0], tray_arr[:, 1], marker="o", markersize=5,
                    linewidth=2.4, color="tab:blue", label="Avance hasta esta iteración", zorder=4)

            ax.scatter(tray_full[0, 0], tray_full[0, 1], marker="s", s=110,
                       color="tab:purple", label="Punto inicial", zorder=6)

            ax.scatter(tray_full[-1, 0], tray_full[-1, 1], marker="*", s=210,
                       color="red", edgecolors="black", linewidths=0.7,
                       label="Óptimo final aproximado", zorder=7)

            ax.scatter(tray_arr[-1, 0], tray_arr[-1, 1], marker="o", s=120,
                       color="tab:green", edgecolors="black", linewidths=0.8,
                       label=f"Punto actual k={fila['k']}", zorder=8)

            if len(tray_arr) >= 2:
                ax.annotate(
                    "",
                    xy=(tray_arr[-1, 0], tray_arr[-1, 1]),
                    xytext=(tray_arr[-2, 0], tray_arr[-2, 1]),
                    arrowprops=dict(arrowstyle="->", color="tab:green", lw=2.5)
                )

            # Línea de búsqueda de la iteración actual si existe
            if paso < len(detalles_wolfe):
                det = detalles_wolfe[paso]
                xk = np.array(det["xk"], dtype=float).flatten()
                dk = np.array(det["dk"], dtype=float).flatten()
                alpha = float(det["alpha_aceptado"])
                x_next = xk + alpha * dk
                ax.plot([xk[0], x_next[0]], [xk[1], x_next[1]],
                        linestyle="--", linewidth=2.0, color="tab:orange",
                        label=r"Línea de búsqueda $x_k+\alpha d_k$", zorder=5)

            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.set_xlabel("x1")
            ax.set_ylabel("x2")
            ax.set_title(f"Avance del método — Iteración k = {fila['k']}")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            st.pyplot(fig)
            plt.close(fig)

        except Exception:
            st.info("No se pudo generar el gráfico de contorno en este paso.")

    else:
        st.info("Gráfico disponible solo para 1 o 2 variables.")


# =====================================================
# PASO A PASO — RAÍCES
# =====================================================

def render_paso_a_paso_raices(historial, f, x_min_graf, x_max_graf):
    total = len(historial)
    if total == 0:
        st.info("No hay iteraciones para mostrar.")
        return

    st.markdown("---")
    st.subheader("🔢 Paso a paso")

    if "raiz_slider" not in st.session_state:
        st.session_state.raiz_slider = 0

    st.session_state.raiz_slider = int(np.clip(st.session_state.raiz_slider, 0, total - 1))

    col_prev, col_slider, col_next = st.columns([1, 6, 1])

    with col_prev:
        if st.button(
            "◀ Anterior",
            key="raiz_prev",
            disabled=(st.session_state.raiz_slider == 0 or total <= 1)
        ):
            st.session_state.raiz_slider -= 1
            st.rerun()

    with col_next:
        if st.button(
            "Siguiente ▶",
            key="raiz_next",
            disabled=(st.session_state.raiz_slider >= total - 1 or total <= 1)
        ):
            st.session_state.raiz_slider += 1
            st.rerun()

    with col_slider:
        if total > 1:
            st.slider("Iteración", min_value=0, max_value=total - 1, key="raiz_slider")
        else:
            st.info("Solo hay una iteración disponible para mostrar.")
            st.session_state.raiz_slider = 0

    paso = st.session_state.raiz_slider
    fila = historial[paso]

    st.markdown(f"#### Iteración k = {fila['k']}  ({paso + 1} / {total})")

    col_a, col_b, col_c = st.columns(3)
    if "xr" in fila:
        with col_a: st.metric("a",  f"{fila['a']:.8f}")
        with col_b: st.metric("b",  f"{fila['b']:.8f}")
        with col_c: st.metric("xr", f"{fila['xr']:.8f}")
        punto_actual = fila["xr"]
    elif "x(k+1)" in fila:
        with col_a: st.metric("x(k)",   f"{fila['x(k)']:.8f}")
        with col_b: st.metric("x(k+1)", f"{fila['x(k+1)']:.8f}")
        err = fila.get("Error absoluto", "-")
        with col_c: st.metric("Error abs.", f"{float(err):.4e}" if err != "-" else "-")
        punto_actual = fila["x(k+1)"]
    else:
        punto_actual = None

    st.markdown("**Historial acumulado hasta esta iteración:**")
    df_acum = pd.DataFrame(historial[:paso + 1])
    cols_sci = ["f(a)", "f(b)", "f(xr)", "f(xk)", "f'(xk)", "Error relativo (%)", "Error absoluto"]
    st.dataframe(preparar_dataframe_display(df_acum, cols_sci, 4), use_container_width=True)

    st.markdown("**Gráfico actualizado:**")
    xs = np.linspace(x_min_graf, x_max_graf, 400)
    try:
        ys = f(xs)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(xs, ys, linewidth=2, label="f(x)"); ax.axhline(0, linewidth=1, color="gray")
        if punto_actual is not None:
            ax.scatter([punto_actual], [float(f(punto_actual))], s=100, color="red",
                       label=f"Iteración {fila['k']}", zorder=5)
        if "xr" in fila:
            ax.axvline(fila["a"], linestyle=":", color="tab:blue",   alpha=0.7, label="a")
            ax.axvline(fila["b"], linestyle=":", color="tab:orange", alpha=0.7, label="b")
        ax.set_xlabel("x"); ax.set_ylabel("f(x)"); ax.set_title(f"Iteración k = {fila['k']}")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
        st.pyplot(fig); plt.close(fig)
    except Exception:
        st.info("No se pudo graficar en este paso.")


# =====================================================
# COMPARADOR DE MÉTODOS — OPTIMIZACIÓN
# =====================================================

def render_comparador_opt(funcion_objetivo, numero_variables, tipo_problema,
                           punto_partida, max_iteraciones, tolerancia,
                           alpha_inicial, beta_wolfe, sigma_wolfe, rho,
                           tipo_busqueda_linea="Wolfe completo"):
    st.markdown("---")
    st.subheader("📊 Comparador de métodos de optimización")

    nombres = ["Gradiente", "Gradiente Conjugado FR", "Newton-Raphson"]
    resultados = {}
    datos = crear_funciones_optimizacion(funcion_objetivo, numero_variables, tipo_problema)
    args  = dict(f=datos["f_trabajo"], gradiente=datos["gradiente"], x0=punto_partida,
                 max_iter=max_iteraciones, tolerancia=tolerancia, alpha_inicial=alpha_inicial,
                 beta_wolfe=beta_wolfe, sigma_wolfe=sigma_wolfe, rho=rho,
                 tipo_busqueda_linea=tipo_busqueda_linea)

    with st.spinner("Ejecutando todos los métodos..."):
        try:
            resultados["Gradiente"] = metodo_gradiente(**args)
        except Exception as e:
            resultados["Gradiente"] = None
            st.warning(f"Gradiente falló: {e}")

        try:
            resultados["Gradiente Conjugado FR"] = metodo_gradiente_conjugado(
                **args,
                hessiana=datos["hessiana"]
            )
        except Exception as e:
            resultados["Gradiente Conjugado FR"] = None
            st.warning(f"Gradiente Conjugado FR falló: {e}")

        try:
            resultados["Newton-Raphson"] = metodo_newton_raphson_optimizacion(
                **args,
                hessiana=datos["hessiana"]
            )
        except Exception as e:
            resultados["Newton-Raphson"] = None
            st.warning(f"Newton-Raphson falló: {e}")

    filas = []
    for nombre in nombres:
        res = resultados.get(nombre)
        if res is None:
            filas.append({"Método": nombre, "x* encontrado": "Error", "f(x*)": "-",
                          "Iteraciones": "-", "Error final": "-", "Criterio": "Error"})
        else:
            x_opt, _, iters, err, criterio, *_ = res
            vo = evaluar_funcion(datos["f_original"], x_opt)
            filas.append({"Método": nombre, "x* encontrado": vector_a_texto(x_opt),
                          "f(x*)": f"{vo:.8f}", "Iteraciones": iters,
                          "Error final ‖∇f‖": f"{err:.4e}", "Criterio de parada": criterio})

    df_comp = pd.DataFrame(filas)
    st.dataframe(df_comp, use_container_width=True)

    # Convergencia superpuesta
    st.markdown("**Convergencia comparada (‖∇f‖ por iteración):**")
    fig, ax = plt.subplots(figsize=(9, 5))
    colores = {"Gradiente": "tab:blue", "Gradiente Conjugado FR": "tab:orange", "Newton-Raphson": "tab:green"}
    for nombre in nombres:
        res = resultados.get(nombre)
        if res is None: continue
        df_h  = pd.DataFrame(res[5])
        vals  = pd.to_numeric(df_h["Error ||∇f||"], errors="coerce").dropna()
        ax.plot(range(len(vals)), vals, marker="o", markersize=3, linewidth=2,
                label=nombre, color=colores[nombre])
    ax.set_xlabel("Iteración"); ax.set_ylabel("‖∇f‖")
    ax.set_title("Comparación de convergencia"); ax.set_yscale("log")
    ax.grid(True, alpha=0.3, which="both"); ax.legend()
    st.pyplot(fig); plt.close(fig)

    # Trayectorias 2D
    if numero_variables == 2:
        st.markdown("**Trayectorias comparadas (curvas de nivel):**")
        todas = []
        for nombre in nombres:
            res = resultados.get(nombre)
            if res: todas.extend(np.array(res[6]).tolist())
        if todas:
            ta  = np.array(todas)
            xv, yv = ta[:,0], ta[:,1]
            mx = max(1.5, (max(xv)-min(xv))*0.5); my = max(1.5, (max(yv)-min(yv))*0.5)
            X, Y = np.meshgrid(np.linspace(min(xv)-mx, max(xv)+mx, 130),
                               np.linspace(min(yv)-my, max(yv)+my, 130))
            try:
                Z = datos["f_original"](X, Y)
                fig2, ax2 = plt.subplots(figsize=(8, 7))
                c = ax2.contour(X, Y, Z, levels=30, linewidths=0.7, alpha=0.8)
                ax2.clabel(c, inline=True, fontsize=7)
                for nombre in nombres:
                    res = resultados.get(nombre)
                    if res is None: continue
                    tn = np.array(res[6])
                    ax2.plot(tn[:,0], tn[:,1], marker="o", markersize=3, linewidth=2,
                             label=nombre, color=colores[nombre])
                    ax2.scatter([tn[-1,0]], [tn[-1,1]], s=120, marker="*",
                                color=colores[nombre], edgecolors="black", linewidths=0.5, zorder=6)
                ax2.scatter([punto_partida[0]], [punto_partida[1]], s=120, marker="s",
                            color="black", label="Punto inicial", zorder=7)
                ax2.set_xlabel("x1"); ax2.set_ylabel("x2")
                ax2.set_title("Trayectorias comparadas"); ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)
                st.pyplot(fig2); plt.close(fig2)
            except Exception:
                st.info("No se pudo generar el gráfico de trayectorias.")

    csv_comp = df_comp.to_csv(index=False).encode("utf-8")
    st.download_button("Descargar comparación en CSV", data=csv_comp,
                       file_name="comparacion_metodos.csv", mime="text/csv")


# =====================================================
# COMPARADOR DE MÉTODOS — RAÍCES
# =====================================================

def render_comparador_raices(funcion_texto, max_iter, tolerancia, a, b, x0_s, x1_s, x0_n):
    st.markdown("---")
    st.subheader("📊 Comparador de métodos de raíces")

    _, _, _, f, df, _ = crear_funcion_una_variable(funcion_texto)
    nombres   = ["Bisección", "Secante", "Newton-Raphson"]
    resultados = {}
    colores    = {"Bisección": "tab:blue", "Secante": "tab:orange", "Newton-Raphson": "tab:green"}

    with st.spinner("Ejecutando todos los métodos..."):
        for nombre, fn in [
            ("Bisección",      lambda: metodo_biseccion(f, a, b, max_iter, tolerancia)),
            ("Secante",        lambda: metodo_secante(f, x0_s, x1_s, max_iter, tolerancia)),
            ("Newton-Raphson", lambda: metodo_newton_raphson_raices(f, df, x0_n, max_iter, tolerancia)),
        ]:
            try:    resultados[nombre] = fn()
            except Exception as e:
                resultados[nombre] = None
                st.warning(f"{nombre} falló: {e}")

    filas = []
    for nombre in nombres:
        res = resultados.get(nombre)
        if res is None:
            filas.append({"Método": nombre, "Raíz": "Error", "f(raíz)": "-",
                          "Iteraciones": "-", "Error final": "-", "Criterio": "Error"})
        else:
            raiz, f_raiz, iters, err, criterio, _ = res
            filas.append({"Método": nombre, "Raíz aproximada": f"{raiz:.10f}",
                          "f(raíz)": f"{f_raiz:.4e}", "Iteraciones": iters,
                          "Error final": f"{err:.4e}" if not np.isnan(err) else "N/A",
                          "Criterio de parada": criterio})

    df_comp = pd.DataFrame(filas)
    st.dataframe(df_comp, use_container_width=True)

    st.markdown("**Convergencia comparada (Error por iteración):**")
    fig, ax = plt.subplots(figsize=(9, 5))
    col_err = {"Bisección": "Error relativo (%)", "Secante": "Error absoluto", "Newton-Raphson": "Error absoluto"}
    for nombre in nombres:
        res = resultados.get(nombre)
        if res is None: continue
        df_h = pd.DataFrame(res[5])
        col  = col_err.get(nombre, "Error absoluto")
        if col in df_h.columns:
            vals = pd.to_numeric(df_h[col], errors="coerce").dropna()
            ax.plot(range(len(vals)), vals, marker="o", markersize=3, linewidth=2,
                    label=nombre, color=colores[nombre])
    ax.set_xlabel("Iteración"); ax.set_ylabel("Error"); ax.set_title("Comparación de convergencia")
    ax.set_yscale("log"); ax.grid(True, alpha=0.3, which="both"); ax.legend()
    st.pyplot(fig); plt.close(fig)

    x_raices = [res[0] for res in resultados.values() if res is not None]
    if x_raices:
        xmn = min(x_raices + [a, b]) - 1; xmx = max(x_raices + [a, b]) + 1
        xs  = np.linspace(xmn, xmx, 500)
        try:
            fig2, ax2 = plt.subplots(figsize=(8, 4))
            ax2.plot(xs, f(xs), linewidth=2, color="black", label="f(x)"); ax2.axhline(0, linewidth=1, color="gray")
            for nombre in nombres:
                res = resultados.get(nombre)
                if res is None: continue
                ax2.scatter([res[0]], [float(f(res[0]))], s=120, label=f"{nombre}: x={res[0]:.6f}",
                            color=colores[nombre], zorder=5)
            ax2.set_xlabel("x"); ax2.set_ylabel("f(x)"); ax2.set_title("Raíces encontradas por cada método")
            ax2.grid(True, alpha=0.3); ax2.legend(fontsize=8)
            st.pyplot(fig2); plt.close(fig2)
        except Exception:
            st.info("No se pudo graficar la comparación.")

    csv_comp = df_comp.to_csv(index=False).encode("utf-8")
    st.download_button("Descargar comparación en CSV", data=csv_comp,
                       file_name="comparacion_raices.csv", mime="text/csv")


# =====================================================
# INTERFAZ PRINCIPAL
# =====================================================

st.markdown("""
<div class="banner-durmientes">
    <div class="banner-content">
        <div class="banner-logo">🌙📈</div>
        <div>
            <div class="banner-title">Los Durmientes</div>
            <div class="banner-subtitle">Aplicación web para métodos de optimización numérica</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<h1>Aplicación Web de Métodos de Optimización</h1>
<h3 style="color:#1684c4; margin-top:-8px;">
Optimización, búsqueda de raíces y Series de Taylor
</h3>
""", unsafe_allow_html=True)

st.info("La app acepta funciones en formato LaTeX o Python. "
        "Ejemplos: `x_1^2 + x_2^2`, `x1**2 + x2**2`, `sin(x)`, `exp(x)`.")

# =====================================================
# TARJETAS INFORMATIVAS PRINCIPALES
# =====================================================

col_info1, col_info2 = st.columns(2)

with col_info1:
    st.markdown("""
    <div class="card">
        <div class="card-title">¿Para qué sirven los métodos de optimización?</div>
        <div class="card-text">
            Los métodos de optimización permiten encontrar la <b>mejor solución posible</b>
            a un problema, ya sea minimizando costos, errores, tiempos o pérdidas, o maximizando
            utilidad, eficiencia o rendimiento.
            <br><br>
            En ingeniería e industria se utilizan cuando existen muchas combinaciones de variables
            y se necesita escoger la alternativa más conveniente.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_info2:
    st.markdown("""
    <div class="card">
        <div class="card-title">Ejemplo industrial: dosificación de hormigón</div>
        <div class="card-text">
            En el área del hormigón, la optimización puede ayudar a encontrar una mezcla eficiente
            que cumpla una resistencia requerida al menor costo posible.
            <div class="card-highlight">
                Variables como cemento, agua, áridos o aditivos pueden ajustarse para mejorar
                costo, trabajabilidad, resistencia y durabilidad.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("")

with st.expander("Guía rápida para escribir funciones"):

    st.markdown(r"""
    **Formato LaTeX:** `x_1^2 + x_2^2`, `100(x_2 - x_1^2)^2 + (1-x_1)^2`, `\frac{x_1^2}{2} + x_2^2`

    **Formato Python:** `x1**2 + x2**2`, `sin(x1) + exp(x2)`

    **Importante:** Para raíces y Taylor use una sola variable: `x` o `x_1`.
    """)

with st.expander("Guía de uso de la página"):

    st.markdown("""
    ### 1. Seleccionar la herramienta

    En la barra lateral izquierda, primero debe elegir el tipo de herramienta que desea utilizar:

    - **Optimización de funciones:** permite minimizar o maximizar funciones usando Gradiente, Fletcher–Reeves o Newton-Raphson.
    - **Búsqueda de raíces:** permite encontrar raíces usando Bisección, Secante o Newton-Raphson para raíces.
    - **Series de Taylor:** permite construir y visualizar una aproximación de Taylor para una función de una variable.

    ---

    ### 2. Módulo de optimización

    Para usar la calculadora de optimización:

    1. Seleccione si desea **Minimizar** o **Maximizar**.
    2. Indique el **número de variables**.
    3. Elija el método:
       - Método del gradiente.
       - Gradiente conjugado Fletcher–Reeves.
       - Método de Newton-Raphson.
    4. Escriba la **función objetivo**.
    5. Ingrese el **punto de partida** separado por comas.
    6. Ajuste tolerancia, máximo de iteraciones y parámetros de búsqueda de línea.
    7. La página actualizará los resultados automáticamente.

    **Ejemplo recomendado para validar la calculadora:**

    `3(x_1 - 1)^2 + 2(x_2 + 2)^2 + (x_1 - 1)(x_2 + 2)`

    Punto de partida:

    `0, 0`

    Resultado esperado:

    `x* = [1, -2]` y `f(x*) = 0`.

    ---

    ### 3. Búsqueda de línea: Armijo y Wolfe

    En optimización, puede elegir entre:

    - **Armijo:** usa solo la condición de disminución suficiente.
    - **Wolfe completo:** usa Armijo más la condición de curvatura.

    La app muestra los intentos de alpha y el valor finalmente aceptado.

    ---

    ### 4. Interpretar los resultados

    La página entrega:

    - El punto óptimo encontrado.
    - El valor de la función en ese punto.
    - La cantidad de iteraciones.
    - El error final.
    - La tabla de iteraciones.
    - El cálculo del gradiente.
    - Gráficos de convergencia y trayectoria.

    Si aparece **“Se alcanzó el máximo de iteraciones”**, no siempre significa que el método esté malo. Puede ocurrir en funciones difíciles, como Rosenbrock, especialmente con el método del gradiente.

    ---

    ### 5. Gráficos de la función

    Si la función tiene:

    - **1 variable:** se muestra el gráfico de la función en 2D.
    - **2 variables:** se muestran curvas de nivel y superficie 3D interactiva.
    - **3 o más variables:** no se grafica la función completa, porque no es posible visualizarla directamente en 2D o 3D.

    ---

    ### 6. Módulo de raíces

    Para buscar raíces:

    1. Seleccione el método.
    2. Escriba una función de una variable.
    3. Ingrese los valores iniciales correspondientes.
    4. Revise la raíz aproximada, la tabla y el gráfico.

    Ejemplo:

    `exp(-x) - x`

    ---

    ### 7. Módulo de Series de Taylor

    Para Taylor:

    1. Escriba una función de una variable.
    2. Defina el punto de expansión.
    3. Seleccione el orden del polinomio.
    4. Revise el polinomio, el gráfico comparativo y el error de aproximación.

    Ejemplo:

    `sin(x)`

    Punto de expansión:

    `0`

    ---

    ### 8. Recomendaciones de uso

    - Use punto decimal, por ejemplo `0.5`, no coma decimal.
    - En puntos de partida use comas para separar variables: `-1.2, 1`.
    - Para potencias puede escribir `x_1^2` o `x1**2`.
    - Para funciones trigonométricas use `sin(x)`, `cos(x)` o `tan(x)`.
    - Si una función no se interpreta, revise paréntesis, variables y operadores.
    """)

tipo_herramienta = st.sidebar.selectbox(
    "Tipo de herramienta",
    ["Optimización de funciones", "Búsqueda de raíces", "Series de Taylor"]
)


# =====================================================
# MÓDULO 1: OPTIMIZACIÓN
# =====================================================

if tipo_herramienta == "Optimización de funciones":
    st.sidebar.header("Parámetros de optimización")
    tipo_problema      = st.sidebar.radio("Tipo de problema", ["Minimizar", "Maximizar"])
    numero_variables   = st.sidebar.number_input("Número de variables", min_value=1, max_value=5, value=2, step=1)
    metodo             = st.sidebar.selectbox("Método de optimización", [
        "Método del gradiente",
        "Método del gradiente conjugado Fletcher–Reeves",
        "Método de Newton-Raphson"
    ])
    funcion_objetivo   = st.sidebar.text_area("Función objetivo", value="x_1^2 + x_2^2", height=80)
    st.sidebar.markdown("**Vista matemática:**")
    mostrar_formula(funcion_objetivo, numero_variables)
    punto_partida_texto = st.sidebar.text_input("Punto de partida", value="1, 1")
    max_iteraciones    = st.sidebar.number_input("Número máximo de iteraciones", min_value=1, max_value=2000, value=100, step=10)
    tolerancia         = st.sidebar.number_input("Tolerancia de convergencia", min_value=1e-12, max_value=1.0, value=1e-6, format="%.10f")
    st.sidebar.subheader("Parámetros de búsqueda de línea")
    tipo_busqueda_linea = st.sidebar.selectbox(
        "Tipo de búsqueda de línea",
        ["Wolfe completo", "Armijo"],
        help="Armijo corresponde a la primera condición de Wolfe. Wolfe completo exige Armijo + curvatura."
    )
    alpha_inicial = st.sidebar.number_input("α inicial", min_value=1e-8, max_value=20.0, value=1.0, format="%.8f")
    rho           = st.sidebar.number_input("ρ - Factor de reducción", min_value=0.01, max_value=0.99, value=0.5, format="%.4f")
    beta_wolfe    = st.sidebar.number_input("β / c1 - Primera condición de Wolfe", min_value=1e-8, max_value=0.5, value=1e-4, format="%.8f")
    sigma_wolfe   = st.sidebar.number_input("σ / c2 - Segunda condición de Wolfe", min_value=0.01, max_value=0.999, value=0.9, format="%.6f")

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Datos ingresados")
        st.write(f"**Tipo de problema:** {tipo_problema}")
        st.write(f"**Número de variables:** {numero_variables}")
        st.write(f"**Método:** {metodo}")
        st.write("**Función objetivo:**"); mostrar_formula(funcion_objetivo, numero_variables)
        st.write(f"**Punto de partida:** {punto_partida_texto}")
    with col2:
        st.subheader("Configuración")
        st.write(f"**Máximo de iteraciones:** {max_iteraciones}")
        st.write(f"**Tolerancia:** {tolerancia}")
        st.write(f"**α inicial:** {alpha_inicial}")
        st.write(f"**ρ:** {rho}")
        st.write(f"**β / c1:** {beta_wolfe}")
        st.write(f"**σ / c2:** {sigma_wolfe}")
        st.write(f"**Búsqueda de línea:** {tipo_busqueda_linea}")
        if tipo_problema == "Maximizar":
            st.info("Para maximizar, la app transforma internamente: max f(x) = min[-f(x)].")

    st.caption("Los resultados se actualizan automáticamente al cambiar cualquier parámetro de la barra lateral.")

    firma_optimizacion = (
        tipo_problema,
        int(numero_variables),
        metodo,
        funcion_objetivo,
        punto_partida_texto,
        int(max_iteraciones),
        float(tolerancia),
        float(alpha_inicial),
        float(rho),
        float(beta_wolfe),
        float(sigma_wolfe),
        tipo_busqueda_linea
    )

    ejecutar = True

    if ejecutar:
        try:
            punto_partida = [float(v.strip()) for v in punto_partida_texto.split(",")]
            if len(punto_partida) != numero_variables:
                st.error("El punto de partida debe tener la misma cantidad de valores que el número de variables.")
            elif not (0 < beta_wolfe < sigma_wolfe < 1):
                st.error("Los parámetros Wolfe deben cumplir: 0 < β < σ < 1.")
            else:
                datos = crear_funciones_optimizacion(funcion_objetivo, numero_variables, tipo_problema)
                args  = dict(f=datos["f_trabajo"], gradiente=datos["gradiente"], x0=punto_partida,
                             max_iter=max_iteraciones, tolerancia=tolerancia, alpha_inicial=alpha_inicial,
                             beta_wolfe=beta_wolfe, sigma_wolfe=sigma_wolfe, rho=rho,
                             tipo_busqueda_linea=tipo_busqueda_linea)

                if metodo == "Método del gradiente":
                    resultado = metodo_gradiente(**args)
                elif metodo == "Método del gradiente conjugado Fletcher–Reeves":
                    resultado = metodo_gradiente_conjugado(**args, hessiana=datos["hessiana"])
                else:
                    resultado = metodo_newton_raphson_optimizacion(**args, hessiana=datos["hessiana"])

                x_opt, _, iteraciones, error_final, criterio, historial, trayectoria, detalles_wolfe = resultado
                valor_original = evaluar_funcion(datos["f_original"], x_opt)

                st.session_state["opt_result"] = resultado
                st.session_state["opt_datos"]  = datos
                st.session_state["opt_params"] = {
                    "tipo_problema": tipo_problema, "numero_variables": numero_variables,
                    "beta_wolfe": beta_wolfe, "sigma_wolfe": sigma_wolfe,
                    "punto_partida": punto_partida, "funcion_objetivo": funcion_objetivo,
                    "max_iteraciones": max_iteraciones, "tolerancia": tolerancia,
                    "alpha_inicial": alpha_inicial, "rho": rho,
                    "tipo_busqueda_linea": tipo_busqueda_linea
                }
                if st.session_state.get("firma_optimizacion") != firma_optimizacion:
                    st.session_state.opt_slider = 0
                    st.session_state.wolfe_iter_persistente = 0
                    st.session_state["firma_optimizacion"] = firma_optimizacion

                st.success("Optimización actualizada correctamente.")

                etq_val = "Valor mínimo f(x)" if tipo_problema == "Minimizar" else "Valor máximo f(x)"
                etq_pnt = "Punto mínimo encontrado" if tipo_problema == "Minimizar" else "Punto máximo encontrado"

                r1, r2, r3, r4 = st.columns(4)
                with r1: st.metric(etq_val, f"{valor_original:.10f}")
                with r2: st.metric("Iteraciones", iteraciones)
                with r3: st.metric("Error final", f"{error_final:.4e}")
                with r4: st.metric("Variables", numero_variables)

                st.write(f"**{etq_pnt}:**"); st.code(vector_a_texto(x_opt))
                st.write("**Criterio de parada:**"); st.info(criterio)

                with st.expander("Ver función, gradiente y Hessiana"):
                    st.write("**Función original:**");          st.latex(sp.latex(datos["funcion_original"]))
                    st.write("**Función usada internamente:**"); st.latex(sp.latex(datos["funcion_trabajo"]))
                    st.write("**Gradiente:**");                  st.latex(sp.latex(sp.Matrix(datos["gradiente_simbolico"])))
                    st.write("**Hessiana:**");                   st.latex(sp.latex(datos["hessiana_simbolica"]))

                # --- SECCIÓN FIJA: cálculo del gradiente ---
                render_gradiente_fijo(datos, historial, trayectoria)

                df_historial = pd.DataFrame(historial)
                st.subheader("Tabla de iteraciones")
                st.dataframe(preparar_dataframe_display(df_historial, ["f trabajo", "Alpha", "β_FR", "Error ||∇f||"], 4),
                             use_container_width=True)

                st.subheader("Gráfico de convergencia")
                fig_conv = graficar_convergencia(df_historial, "Error ||∇f||")
                st.pyplot(fig_conv); plt.close(fig_conv)

                detalle_wolfe_graf = detalles_wolfe[0] if detalles_wolfe else None

                if numero_variables == 1:
                    st.subheader("Gráfico 1D con zonas Wolfe")
                    fig_1d = graficar_funcion_optimizacion_1d(
                        datos["f_original"], datos["f_trabajo"], datos["gradiente"],
                        trayectoria, x_opt, tipo_problema, detalle_wolfe_graf, beta_wolfe, sigma_wolfe)
                    st.pyplot(fig_1d); plt.close(fig_1d)
                elif numero_variables == 2:
                    st.subheader("Curvas de nivel con zonas Wolfe")
                    fig_cont = graficar_contorno_con_wolfe(
                        datos["f_original"], datos["f_trabajo"], datos["gradiente"],
                        trayectoria, x_opt, tipo_problema, detalle_wolfe_graf, beta_wolfe, sigma_wolfe)
                    if fig_cont:
                        st.pyplot(fig_cont); plt.close(fig_cont)

                st.markdown("---")
                render_graficos_interactivos_funcion(
                    datos=datos,
                    trayectoria=trayectoria,
                    x_opt=x_opt,
                    tipo_problema=tipo_problema,
                    numero_variables=numero_variables
                )

                csv = df_historial.to_csv(index=False).encode("utf-8")
                st.download_button("Descargar tabla en CSV", data=csv,
                                   file_name="resultados_optimizacion.csv", mime="text/csv")

        except Exception as e:
            st.error("Ocurrió un error al ejecutar la optimización.")
            st.code(str(e))

    # --- PASO A PASO ---
    if "opt_result" in st.session_state:
        x_opt, _, iters, err_f, crit, historial, trayectoria, dw = st.session_state["opt_result"]
        datos  = st.session_state["opt_datos"]
        params = st.session_state["opt_params"]
        render_paso_a_paso_opt(historial, trayectoria, datos,
                               params["tipo_problema"], params["beta_wolfe"],
                               params["sigma_wolfe"], params["numero_variables"],
                               detalles_wolfe=dw)


    # --- VISUALIZACIÓN DETALLADA DE BÚSQUEDA DE LÍNEA PERSISTENTE ---
    if "opt_result" in st.session_state:
        _, _, _, _, _, historial, trayectoria, detalles_wolfe = st.session_state["opt_result"]
        datos  = st.session_state["opt_datos"]
        params = st.session_state["opt_params"]

        if detalles_wolfe:
            titulo_busqueda = "Visualización detallada de Wolfe" if params.get("tipo_busqueda_linea", "Wolfe completo") == "Wolfe completo" else "Visualización detallada de Armijo"
            st.markdown("---")
            st.subheader(titulo_busqueda)

            opciones = [f"Iteración {d['k']}" for d in detalles_wolfe]
            idx_w = st.selectbox(
                "Iteración para visualizar la búsqueda de línea",
                range(len(opciones)),
                format_func=lambda i: opciones[i],
                key="wolfe_iter_persistente"
            )

            detalle_sel = detalles_wolfe[idx_w]
            fig_w = graficar_wolfe_unificado(
                datos["f_trabajo"],
                datos["gradiente"],
                detalle_sel,
                params["beta_wolfe"],
                params["sigma_wolfe"]
            )
            st.pyplot(fig_w)
            plt.close(fig_w)

            st.markdown(
                f"""
                **Resumen de la iteración {detalle_sel['k']}:**

                - **Tipo de búsqueda:** `{params.get('tipo_busqueda_linea', 'Wolfe completo')}`
                - **α aceptado:** `{detalle_sel['alpha_aceptado']:.4e}`
                - **φ(0):** `{detalle_sel['phi0']:.4e}`
                - **φ'(0):** `{detalle_sel['phi0_prime']:.4e}`
                - **σφ'(0):** `{detalle_sel['sigma_phi0_prime']:.4e}`
                """
            )

            df_wolfe = pd.DataFrame(detalle_sel["intentos"])
            df_wolfe_display = preparar_dataframe_display(
                df_wolfe,
                ["alpha", "phi(alpha)", "armijo_rhs", "phi'(alpha)"],
                decimales=4
            )
            st.write("**Intentos de búsqueda lineal:**")
            st.dataframe(df_wolfe_display, use_container_width=True)

    # --- COMPARADOR ---
    if "opt_params" in st.session_state:
        params = st.session_state["opt_params"]
        if st.button("📊 Comparar todos los métodos"):
            render_comparador_opt(
                funcion_objetivo=params["funcion_objetivo"],
                numero_variables=params["numero_variables"],
                tipo_problema=params["tipo_problema"],
                punto_partida=params["punto_partida"],
                max_iteraciones=params["max_iteraciones"],
                tolerancia=params["tolerancia"],
                alpha_inicial=params["alpha_inicial"],
                beta_wolfe=params["beta_wolfe"],
                sigma_wolfe=params["sigma_wolfe"],
                rho=params["rho"],
                tipo_busqueda_linea=params.get("tipo_busqueda_linea", "Wolfe completo")
            )


# =====================================================
# MÓDULO 2: BÚSQUEDA DE RAÍCES
# =====================================================

elif tipo_herramienta == "Búsqueda de raíces":
    st.sidebar.header("Parámetros de raíces")
    metodo_raiz  = st.sidebar.selectbox("Método", ["Bisección", "Secante", "Newton-Raphson para raíces"])
    funcion_texto = st.sidebar.text_area("Función f(x)", value="exp(-x) - x", height=80)
    st.sidebar.markdown("**Vista matemática:**")
    mostrar_formula(funcion_texto, 1)
    max_iter   = st.sidebar.number_input("Máximo de iteraciones", min_value=1, max_value=1000, value=50, step=10)
    tolerancia = st.sidebar.number_input("Tolerancia", min_value=1e-12, max_value=1.0, value=1e-6, format="%.10f")
    a    = st.sidebar.number_input("Límite inferior a (Bisección)", value=0.0)
    b    = st.sidebar.number_input("Límite superior b (Bisección)", value=1.0)
    x0_s = st.sidebar.number_input("x0 (Secante)", value=0.0)
    x1_s = st.sidebar.number_input("x1 (Secante)", value=1.0)
    x0_n = st.sidebar.number_input("x0 (Newton-Raphson)", value=0.0)

    st.subheader("Búsqueda de raíces")
    st.write(f"**Método seleccionado:** {metodo_raiz}")
    mostrar_formula(funcion_texto, 1)

    st.caption("Los resultados se actualizan automáticamente al cambiar cualquier parámetro de la barra lateral.")

    firma_raices = (
        metodo_raiz,
        funcion_texto,
        int(max_iter),
        float(tolerancia),
        float(a),
        float(b),
        float(x0_s),
        float(x1_s),
        float(x0_n)
    )

    ejecutar_raiz = True

    if ejecutar_raiz:
        try:
            x_sym, funcion_simbolica, derivada, f, df, texto_convertido = crear_funcion_una_variable(funcion_texto)

            if metodo_raiz == "Bisección":
                raiz, f_raiz, iteraciones, error, criterio, historial = metodo_biseccion(f, a, b, max_iter, tolerancia)
                x_min_graf = min(a, b, raiz) - 1; x_max_graf = max(a, b, raiz) + 1
            elif metodo_raiz == "Secante":
                raiz, f_raiz, iteraciones, error, criterio, historial = metodo_secante(f, x0_s, x1_s, max_iter, tolerancia)
                x_min_graf = min(x0_s, x1_s, raiz) - 1; x_max_graf = max(x0_s, x1_s, raiz) + 1
            else:
                raiz, f_raiz, iteraciones, error, criterio, historial = metodo_newton_raphson_raices(f, df, x0_n, max_iter, tolerancia)
                x_min_graf = raiz - 5; x_max_graf = raiz + 5

            st.session_state["raiz_result"] = (raiz, f_raiz, iteraciones, error, criterio, historial)
            st.session_state["raiz_f"]      = f
            st.session_state["raiz_graf"]   = (x_min_graf, x_max_graf)
            st.session_state["raiz_params"] = {
                "funcion_texto": funcion_texto, "max_iter": max_iter, "tolerancia": tolerancia,
                "a": a, "b": b, "x0_s": x0_s, "x1_s": x1_s, "x0_n": x0_n
            }
            if st.session_state.get("firma_raices") != firma_raices:
                st.session_state.raiz_slider = 0
                st.session_state["firma_raices"] = firma_raices

            st.success("Método actualizado correctamente.")
            r1, r2, r3 = st.columns(3)
            with r1: st.metric("Raíz aproximada", f"{raiz:.10f}")
            with r2: st.metric("f(raíz)", f"{f_raiz:.4e}")
            with r3: st.metric("Iteraciones", iteraciones)
            st.info(criterio)

            with st.expander("Ver función y derivada"):
                st.latex(sp.latex(funcion_simbolica)); st.latex(sp.latex(derivada))

            df_hist = pd.DataFrame(historial)
            st.subheader("Tabla de iteraciones")
            st.dataframe(preparar_dataframe_display(df_hist,
                ["f(a)", "f(b)", "f(xr)", "f(xk)", "f'(xk)", "Error relativo (%)", "Error absoluto"], 4),
                use_container_width=True)

            st.subheader("Gráfico de la función")
            fig = graficar_funcion_una_variable(f, x_min_graf, x_max_graf, raiz, "Raíz aproximada")
            st.pyplot(fig); plt.close(fig)

            col_e = "Error absoluto" if "Error absoluto" in df_hist.columns else "Error relativo (%)"
            df_p  = df_hist.dropna(subset=[col_e])
            if not df_p.empty:
                st.subheader("Gráfico de convergencia")
                fig_c = graficar_convergencia(df_p, col_e)
                st.pyplot(fig_c); plt.close(fig_c)

        except Exception as e:
            st.error("Ocurrió un error al ejecutar el método.")
            st.code(str(e))

    # --- PASO A PASO ---
    if "raiz_result" in st.session_state:
        _, _, _, _, _, historial = st.session_state["raiz_result"]
        f = st.session_state["raiz_f"]
        x_min_g, x_max_g = st.session_state["raiz_graf"]
        render_paso_a_paso_raices(historial, f, x_min_g, x_max_g)

    # --- COMPARADOR ---
    if "raiz_params" in st.session_state:
        p = st.session_state["raiz_params"]
        if st.button("📊 Comparar todos los métodos de raíces"):
            render_comparador_raices(
                funcion_texto=p["funcion_texto"], max_iter=p["max_iter"], tolerancia=p["tolerancia"],
                a=p["a"], b=p["b"], x0_s=p["x0_s"], x1_s=p["x1_s"], x0_n=p["x0_n"]
            )


# =====================================================
# MÓDULO 3: SERIES DE TAYLOR
# =====================================================

else:
    st.sidebar.header("Parámetros de Taylor")
    funcion_taylor = st.sidebar.text_area("Función f(x)", value="sin(x)", height=80)
    st.sidebar.markdown("**Vista matemática:**")
    mostrar_formula(funcion_taylor, 1)
    punto_a = st.sidebar.number_input("Punto de expansión a", value=0.0)
    orden   = st.sidebar.number_input("Orden del polinomio", min_value=0, max_value=20, value=5, step=1)
    x_min   = st.sidebar.number_input("Límite inferior del gráfico", value=-5.0)
    x_max   = st.sidebar.number_input("Límite superior del gráfico", value=5.0)

    st.subheader("Series de Taylor")
    mostrar_formula(funcion_taylor, 1)

    st.caption("Los resultados se actualizan automáticamente al cambiar cualquier parámetro de la barra lateral.")

    firma_taylor = (
        funcion_taylor,
        float(punto_a),
        int(orden),
        float(x_min),
        float(x_max)
    )

    if True:
        try:
            if x_min >= x_max:
                st.error("El límite inferior debe ser menor que el límite superior.")
            else:
                x, funcion_simbolica, polinomio, f_original, f_taylor, texto_convertido = calcular_taylor(
                    funcion_taylor, punto_a, int(orden))
                st.success("Serie de Taylor calculada correctamente.")
                st.write("**Función original:**");      st.latex(sp.latex(funcion_simbolica))
                st.write(f"**Polinomio de orden {orden} alrededor de a = {punto_a}:**")
                st.latex(sp.latex(polinomio))

                st.subheader("Gráfico comparativo")
                fig = graficar_taylor(f_original, f_taylor, x_min, x_max, punto_a)
                st.pyplot(fig); plt.close(fig)

                xs         = np.linspace(x_min, x_max, 200)
                error_abs  = np.abs(f_original(xs) - f_taylor(xs))
                df_error   = pd.DataFrame({"x": xs, "f(x)": f_original(xs),
                                           "Taylor(x)": f_taylor(xs), "Error absoluto": error_abs})
                st.subheader("Error de aproximación")
                st.metric("Error absoluto máximo en el intervalo", f"{np.nanmax(error_abs):.4e}")
                st.dataframe(preparar_dataframe_display(df_error, ["f(x)", "Taylor(x)", "Error absoluto"], 4),
                             use_container_width=True)

                # --- Paso a paso por orden ---
                st.markdown("---")
                st.subheader("🔢 Paso a paso — Construcción del polinomio por orden")

                if "tay_slider" not in st.session_state:
                    st.session_state.tay_slider = 0

                if st.session_state.get("firma_taylor") != firma_taylor:
                    st.session_state.tay_slider = 0
                    st.session_state["firma_taylor"] = firma_taylor

                st.session_state.tay_slider = int(np.clip(st.session_state.tay_slider, 0, int(orden)))

                col_prev, col_slider, col_next = st.columns([1, 6, 1])
                with col_prev:
                    if st.button("◀ Anterior", key="tay_prev", disabled=(st.session_state.tay_slider == 0)):
                        st.session_state.tay_slider -= 1
                        st.rerun()
                with col_next:
                    if st.button("Siguiente ▶", key="tay_next", disabled=(st.session_state.tay_slider >= int(orden))):
                        st.session_state.tay_slider += 1
                        st.rerun()
                with col_slider:
                    if int(orden) > 0:
                        st.slider("Orden", min_value=0, max_value=int(orden), key="tay_slider")
                    else:
                        st.info("Solo hay orden 0 disponible para mostrar.")
                        st.session_state.tay_slider = 0

                orden_actual = st.session_state.tay_slider

                orden_actual = st.session_state.tay_slider
                _, _, poli_p, _, f_tay_p, _ = calcular_taylor(funcion_taylor, punto_a, orden_actual)

                st.markdown(f"**Polinomio de orden {orden_actual}:**")
                st.latex(sp.latex(poli_p))

                filas_t = []
                for n in range(orden_actual + 1):
                    der_n   = sp.diff(funcion_simbolica, x, n)
                    val_der = der_n.subs(x, punto_a)
                    termino = val_der / sp.factorial(n) * (x - punto_a)**n
                    filas_t.append({"n": n, f"f^(n)({punto_a})": float(val_der),
                                    "n!": int(sp.factorial(n)), "Término": sp.latex(termino)})
                st.markdown("**Términos acumulados:**")
                st.dataframe(pd.DataFrame(filas_t), use_container_width=True)

                xs_g = np.linspace(x_min, x_max, 400)
                try:
                    fig_t, ax_t = plt.subplots(figsize=(7, 4))
                    ax_t.plot(xs_g, f_original(xs_g), linewidth=2, label="Función original")
                    ax_t.plot(xs_g, f_tay_p(xs_g), linestyle="--", linewidth=2, label=f"Taylor orden {orden_actual}")
                    ax_t.axvline(punto_a, linestyle=":", color="gray", label="Punto de expansión")
                    ax_t.set_ylim(np.nanpercentile(f_original(xs_g), 1)-1, np.nanpercentile(f_original(xs_g), 99)+1)
                    ax_t.set_xlabel("x"); ax_t.set_ylabel("y"); ax_t.set_title(f"Taylor orden {orden_actual}")
                    ax_t.grid(True, alpha=0.3); ax_t.legend()
                    st.pyplot(fig_t); plt.close(fig_t)
                except Exception:
                    st.info("No se pudo graficar este orden.")

        except Exception as e:
            st.error("Ocurrió un error al calcular la Serie de Taylor.")
            st.code(str(e))


# =====================================================
# FOOTER
# =====================================================
st.markdown("""
<div class="footer-durmientes">
    Proyecto universitario · Métodos Numéricos y Optimización · Grupo Los Durmientes
</div>
""", unsafe_allow_html=True)
