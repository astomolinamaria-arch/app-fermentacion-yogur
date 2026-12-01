import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split


def f_crecimiento(t, X, mu=0.65, K=8.0):
    return mu * X * (1.0 - X / K)


def solucion_analitica(t, X0=0.5, K=8.0, mu=0.65):
    t_arr = np.asarray(t, dtype=float)
    A = (K - X0) / X0
    return K / (1.0 + A * np.exp(-mu * t_arr))


def tiempo_analitico_objetivo(X_obj=6.0, X0=0.5, K=8.0, mu=0.65):
    if not (X0 < X_obj < K) or mu <= 0:
        return np.nan
    return float(np.log((X_obj * (K - X0)) / (X0 * (K - X_obj))) / mu)


def RK3(h, t_final=8.0, X0=0.5, K=8.0, mu=0.65):
    t = np.arange(0.0, t_final + h / 2.0, h)
    X = np.zeros(len(t))
    X[0] = X0

    for i in range(len(t) - 1):
        k1 = f_crecimiento(t[i], X[i], mu=mu, K=K)
        k2 = f_crecimiento(t[i] + h / 2.0, X[i] + h * k1 / 2.0, mu=mu, K=K)
        k3 = f_crecimiento(t[i] + h, X[i] - h * k1 + 2.0 * h * k2, mu=mu, K=K)
        X[i + 1] = X[i] + (h / 6.0) * (k1 + 4.0 * k2 + k3)

    return t, X


def RK4(h, t_final=8.0, X0=0.5, K=8.0, mu=0.65):
    t = np.arange(0.0, t_final + h / 2.0, h)
    X = np.zeros(len(t))
    X[0] = X0

    for i in range(len(t) - 1):
        k1 = f_crecimiento(t[i], X[i], mu=mu, K=K)
        k2 = f_crecimiento(t[i] + h / 2.0, X[i] + h * k1 / 2.0, mu=mu, K=K)
        k3 = f_crecimiento(t[i] + h / 2.0, X[i] + h * k2 / 2.0, mu=mu, K=K)
        k4 = f_crecimiento(t[i] + h, X[i] + h * k3, mu=mu, K=K)
        X[i + 1] = X[i] + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return t, X


def tabla_convergencia(pasos=(1.0, 0.5, 0.25), t_final=8.0, X0=0.5, K=8.0, mu=0.65):
    filas = []
    for h in pasos:
        t3, X3 = RK3(h, t_final=t_final, X0=X0, K=K, mu=mu)
        t4, X4 = RK4(h, t_final=t_final, X0=X0, K=K, mu=mu)

        err3 = np.abs(X3 - solucion_analitica(t3, X0=X0, K=K, mu=mu))
        err4 = np.abs(X4 - solucion_analitica(t4, X0=X0, K=K, mu=mu))

        filas.append({
            "Método": "RK3",
            "Paso (h)": h,
            "Biomasa final (g/L)": round(float(X3[-1]), 6),
            "Error máximo": round(float(np.max(err3)), 8),
            "Error final": round(float(err3[-1]), 8),
        })
        filas.append({
            "Método": "RK4",
            "Paso (h)": h,
            "Biomasa final (g/L)": round(float(X4[-1]), 6),
            "Error máximo": round(float(np.max(err4)), 8),
            "Error final": round(float(err4[-1]), 8),
        })

    return pd.DataFrame(filas)


def tiempo_alcanzar_objetivo(t, X, objetivo=6.0):
    indices = np.where(X >= objetivo)[0]
    if len(indices) == 0:
        return None
    i = indices[0]
    if i == 0 or X[i] == X[i - 1]:
        return float(t[i])
    return float(t[i - 1] + ((objetivo - X[i - 1]) * (t[i] - t[i - 1]) / (X[i] - X[i - 1])))


def calibrar_mu_sintetico(
    t_final=8.0,
    dt_obs=0.5,
    ruido_std=0.12,
    X0=0.5,
    K=8.0,
    mu_real=0.65,
    test_size=0.25,
    seed_datos=42,
    seed_split=42,
):
    rng = np.random.default_rng(seed_datos)
    tiempos_obs = np.arange(0.0, t_final + 1e-9, dt_obs)
    biomasa_real = solucion_analitica(tiempos_obs, X0=X0, K=K, mu=mu_real)
    biomasa_obs = np.clip(biomasa_real + rng.normal(0.0, ruido_std, len(tiempos_obs)), 1e-4, K * 1.1)

    t_train, t_test, X_train, X_test = train_test_split(
        tiempos_obs, biomasa_obs, test_size=test_size, random_state=seed_split
    )

    def funcion_error(mu_est):
        pred = solucion_analitica(t_train, X0=X0, K=K, mu=mu_est)
        return float(np.mean((X_train - pred) ** 2))

    ajuste = minimize_scalar(funcion_error, bounds=(0.1, 1.2), method="bounded")
    mu_est = float(ajuste.x)

    X_pred_test = solucion_analitica(t_test, X0=X0, K=K, mu=mu_est)
    rmse = float(np.sqrt(mean_squared_error(X_test, X_pred_test)))

    df_val = pd.DataFrame({
        "Tiempo (h)": t_test,
        "Observada (g/L)": X_test,
        "Predicha (g/L)": X_pred_test,
        "Error abs. (g/L)": np.abs(X_test - X_pred_test),
    }).sort_values("Tiempo (h)").reset_index(drop=True)

    return {
        "mu_estimado": mu_est,
        "rmse_test": rmse,
        "t_train": t_train,
        "X_train": X_train,
        "t_test": t_test,
        "X_test": X_test,
        "tabla_validacion": df_val,
    }


def bootstrap_tiempo_objetivo(
    t_train,
    X_train,
    X0=0.5,
    K=8.0,
    X_obj=6.0,
    n_boot=500,
    seed=123,
):
    rng = np.random.default_rng(seed)
    tiempos_b = []
    n = len(t_train)

    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        tb = t_train[idx]
        Xb = X_train[idx]

        def err_b(mu_b):
            pred = solucion_analitica(tb, X0=X0, K=K, mu=mu_b)
            return float(np.mean((Xb - pred) ** 2))

        res = minimize_scalar(err_b, bounds=(0.1, 1.2), method="bounded")
        t_ob = tiempo_analitico_objetivo(X_obj=X_obj, X0=X0, K=K, mu=float(res.x))
        if not np.isnan(t_ob):
            tiempos_b.append(t_ob)

    arr = np.array(tiempos_b)
    return {
        "tiempos": arr,
        "li_95": float(np.percentile(arr, 2.5)),
        "ls_95": float(np.percentile(arr, 97.5)),
    }


def optimizar_volumen_kkt(a=0.15, b=1.2, c=5.0, p=4.5, V_max=12.0, V_real=7.5):
    def costo_total(V):
        return a * (V ** 2) + b * V + c

    def utilidad(V):
        return (p - b) * V - a * (V ** 2) - c

    def costo_unitario(V):
        return costo_total(V) / V

    if a > 0:
        V_libre = (p - b) / (2.0 * a)
        if V_libre <= 0.01:
            V_lagrange = 0.01
            lambda_opt = 0.0
        elif V_libre <= V_max:
            V_lagrange = V_libre
            lambda_opt = 0.0
        else:
            V_lagrange = V_max
            lambda_opt = max(0.0, (p - b) - 2.0 * a * V_max)
    else:
        V_lagrange = V_max if (p - b) >= 0 else 0.01
        lambda_opt = max(0.0, p - b) if (p - b) >= 0 else 0.0

    res = minimize(lambda V: -utilidad(V[0]), x0=[min(max(V_real, 0.1), V_max)], bounds=[(0.01, V_max)])
    V_scipy = float(res.x[0])

    g_val = V_scipy - V_max
    grad_lagrangiano = (p - b) - 2.0 * a * V_scipy - lambda_opt

    kkt_df = pd.DataFrame({
        "Condición KKT": [
            "1. Viabilidad primaria (V* - V_max <= 0)",
            "2. Viabilidad dual (lambda >= 0)",
            "3. Holgura complementaria (lambda * g(V*) == 0)",
            "4. Gradiente del Lagrangiano (~0)",
        ],
        "Valor": [
            round(float(g_val), 6),
            round(float(lambda_opt), 6),
            round(float(lambda_opt * g_val), 6),
            round(float(grad_lagrangiano), 6),
        ],
        "Cumple": [
            bool(g_val <= 1e-5),
            bool(lambda_opt >= -1e-5),
            bool(abs(lambda_opt * g_val) < 1e-5),
            bool(abs(grad_lagrangiano) < 1e-3),
        ],
    })

    return {
        "V_lagrange": float(V_lagrange),
        "V_scipy": V_scipy,
        "lambda_opt": float(lambda_opt),
        "utilidad_real": float(utilidad(V_real)),
        "utilidad_opt": float(utilidad(V_scipy)),
        "costo_total_real": float(costo_total(V_real)),
        "costo_total_opt": float(costo_total(V_scipy)),
        "costo_unitario_real": float(costo_unitario(V_real)),
        "costo_unitario_opt": float(costo_unitario(V_scipy)),
        "kkt_df": kkt_df,
        "utilidad_fn": utilidad,
        "costo_total_fn": costo_total,
        "costo_unitario_fn": costo_unitario,
    }
