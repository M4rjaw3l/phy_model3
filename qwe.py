import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal

# --- Физические константы (электрон, единицы: нм и эВ) ---
HBAR = 1.054571817e-34
M_E = 9.1093837015e-31
EV = 1.602176634e-19
NM = 1e-9
C_KIN = (HBAR**2) / (2 * M_E * EV * NM**2)  # ≈ 0.0381 эВ·нм²


def ask_float(prompt, default):
    val = input(f"{prompt} [по умолчанию {default}]: ").strip().replace(",", ".")
    return float(val) if val else float(default)


def ask_int(prompt, default):
    val = input(f"{prompt} [по умолчанию {default}]: ").strip()
    return int(val) if val else int(default)


def make_analytical_potential(expr, a):
    """Создает функцию потенциала из строковой формулы."""
    allowed_names = {
        "a": a, "pi": np.pi, "e": np.e, "np": np,
        "sin": np.sin, "cos": np.cos, "tan": np.tan,
        "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "abs": np.abs,
    }

    def func(x):
        env = dict(allowed_names)
        env["x"] = x
        res = eval(expr, {"__builtins__": {}}, env)
        return np.broadcast_to(np.asarray(res, dtype=float), x.shape).copy()

    return func


def get_potential_from_user(a):
    print("\nВыберите способ задания потенциала U(x) на [0, a]:")
    print("  1 — Аналитическая формула (например: 2*(x - a/2)**2 или 0)")
    print("  2 — Ввести таблицу точек (x, U) вручную")
    print("  3 — Загрузить таблицу из файла (.txt / .csv, 2 столбца: x и U)")
    mode = input("Ваш выбор [1]: ").strip() or "1"

    if mode == "1":
        default_expr = "15*(x/a - 0.5)**4 - 4*(x/a - 0.5)**2 + 0.8*(x/a - 0.5) + 0.5"
        print("Доступные переменные и функции: x, a, pi, sin, cos, exp, sqrt, abs, **")
        expr = input(f"Введите формулу U(x) в эВ\n  [по умолчанию {default_expr}]: ").strip()
        expr = expr or default_expr
        return make_analytical_potential(expr, a), f"U(x) = {expr}"

    elif mode == "2":
        print(f"Вводите пары 'x U' через пробел (x от 0 до {a} нм, U в эВ).")
        print("Для завершения ввода оставьте строку пустой и нажмите Enter:")
        xs, us = [], []
        while True:
            line = input(f"  Точка {len(xs) + 1}: ").strip().replace(",", ".")
            if not line:
                if len(xs) >= 2:
                    break
                print("  Нужно минимум 2 точки.")
                continue
            parts = line.split()
            if len(parts) != 2:
                print("  Введите ровно два числа через пробел.")
                continue
            xs.append(float(parts[0]))
            us.append(float(parts[1]))

        order = np.argsort(xs)
        x_tab, u_tab = np.array(xs)[order], np.array(us)[order]
        return lambda x: np.interp(x, x_tab, u_tab), "Табличный потенциал (ввод вручную)"

    elif mode == "3":
        path = input("Укажите путь к файлу (например, potential.txt): ").strip().strip('"')
        data = np.loadtxt(path)
        x_tab, u_tab = data[:, 0], data[:, 1]
        order = np.argsort(x_tab)
        x_tab, u_tab = x_tab[order], u_tab[order]
        return lambda x: np.interp(x, x_tab, u_tab), f"Табличный потенциал ({path})"

    else:
        raise ValueError("Неизвестный режим. Выберите 1, 2 или 3.")


def solve_schrodinger(a, potential_func, N=1000, finite_walls=False, u_out=5.0, pad_ratio=1.0, max_states=5):
    if finite_walls:
        pad = a * pad_ratio
        x_full = np.linspace(-pad, a + pad, N + 2)
    else:
        x_full = np.linspace(0.0, a, N + 2)

    h = x_full[1] - x_full[0]
    x = x_full[1:-1]

    U = np.full_like(x, u_out, dtype=float)
    inside = (x >= 0.0) & (x <= a)
    U[inside] = potential_func(x[inside])

    d = (2.0 * C_KIN / h**2) + U
    e = np.full(N - 1, -C_KIN / h**2)

    if finite_walls:
        E_all, psi_all = eigh_tridiagonal(d, e, select="v", select_range=(U.min() - 1.0, u_out - 1e-6))
        E = E_all[:max_states]
        psi = psi_all[:, :max_states]
    else:
        E, psi = eigh_tridiagonal(d, e, select="i", select_range=(0, max_states - 1))

    psi = psi / np.sqrt(h)
    return x, U, E, psi


def plot_results(x, U, E, psi, a, label_text):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    if len(E) > 1:
        scale = 0.35 * np.min(np.diff(E)) / np.max(np.abs(psi))
    else:
        scale = 0.5 / np.max(np.abs(psi))

    ax1.plot(x, U, color="black", linewidth=2.2, label="$U(x)$")
    for n, En in enumerate(E):
        ax1.axhline(En, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
        ax1.plot(x, En + psi[:, n] * scale, linewidth=1.8, label=f"$n={n+1},\\ E={En:.3f}$ эВ")

    ax1.axvline(0, color="black", linestyle=":", alpha=0.4)
    ax1.axvline(a, color="black", linestyle=":", alpha=0.4)
    ax1.set_title("Энергетические уровни и $\\psi_n(x)$")
    ax1.set_xlabel("$x$, нм")
    ax1.set_ylabel("Энергия, эВ")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=0.3)

    for n in range(len(E)):
        ax2.plot(x, psi[:, n]**2, linewidth=1.8, label=f"$|\\psi_{{{n+1}}}(x)|^2$")

    ax2.set_title("Плотность вероятности $|\\psi_n(x)|^2$")
    ax2.set_xlabel("$x$, нм")
    ax2.set_ylabel("$|\\psi(x)|^2$, нм$^{-1}$")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.suptitle(f"Связанные состояния ({label_text})", fontsize=12)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    print("=== Моделирование 1D уравнения Шредингера ===")
    a = ask_float("Ширина ямы a (нм)", 2.0)
    N = ask_int("Количество узлов сетки N", 1000)
    max_states = ask_int("Максимальное число уровней для вывода", 5)

    walls = input("Конечные стенки за пределами [0, a]? (y/n) [n]: ").strip().lower()
    finite_walls = walls in ("y", "yes", "д", "да")
    u_out = ask_float("Высота стенок U_out вне ямы (эВ)", 5.0) if finite_walls else 0.0

    potential_func, label_text = get_potential_from_user(a)

    x, U, E, psi = solve_schrodinger(
        a=a,
        potential_func=potential_func,
        N=N,
        finite_walls=finite_walls,
        u_out=u_out,
        max_states=max_states,
    )

    if len(E) == 0:
        print("\nСвязанных состояний с энергией ниже U_out не найдено. Увеличьте U_out или ширину ямы.")
    else:
        print("\nНайденные собственные значения энергии (эВ):")
        for i, energy in enumerate(E, start=1):
            print(f"  n = {i}: E = {energy:.6f} эВ")
        plot_results(x, U, E, psi, a, label_text)


