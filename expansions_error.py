import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve
import math
import scipy.special as sc


# --- GLOBAL CONSTANTS ---
# Tolerance for root finding in Taylor error
TOL_DEFAULT = 1e-8


#########################################
#              TAYLOR EXPANSION ERRORS
#########################################
def product_term(p):
    """
    Computes the product term Prod_{k=1}^p(2/(p+k)).

    Args:
        p (int): A positive integer.

    Returns:
        float: The value of the product term.
    """
    if p <= 0:
        raise ValueError("p must be a positive integer.")

    # Using numpy.prod for efficient calculation.
    return np.prod([2 / (p + k) for k in range(1, p + 1)])


def taylor_error_solve_for_t0(h, p, epsilon, xTOL= TOL_DEFAULT):
    """
    Given h and p, solves for t_0 such that F(h, t_0, p) = epsilon.
    This is done by solving the equivalent logarithmic equation.

    Args:
        h (float): A strictly positive number.
        p (int): A positive integer; plays the role of N=2p, where N is the order we stop Taylor
        epsilon (float): A very small positive number.

    Returns:
        float: The value of t_0.
    """

    # The equation F(h,t,p) = epsilon is equivalent to
    # (t+h)^2/2 + (2p+1)ln(t) = ln(epsilon) - ln(C(p)),
    # where C(p) is the product term.

    # We define a function whose root we want to find.
    def func_to_solve(t):
        if t <= 0:
            # fsolve needs a valid domain; return a large number for t <= 0
            return np.inf

        # Calculate the product term C(p).
        C_p = product_term(p)

        # The equation to solve for t is:
        return (t + h) ** 2 / 2.0 + (2 * p + 1) * np.log(t) - np.log(epsilon) + np.log(C_p)

    # Use fsolve to find the root. A small positive guess is a good starting point.
    # xtol is the tolerance criterion: the largest relative error allowed when stopping the algo.
    t0_guess = 0.0001
    t0 = fsolve(func_to_solve, t0_guess, xtol=xTOL)

    # fsolve returns an array, so we take the "first element".
    return t0[0]


def taylor_error_plot_t0_vs_h(p, h_max, epsilon, num_points=100):
    """
    Draws the graph of t_0 as a function of h.

    Args:
        p (int): A positive integer; plays the role of N=2p, where N is the order we stop Taylor
        h_max (float): The maximum value for h.
        epsilon (float): The target value for the function F.
        num_points (int): The number of points to use for the plot.
    """
    # Create an array of h values from a small number to h_max.
    # Start slightly above zero to avoid issues with the log of zero.
    h_values = np.linspace(0.01, h_max, num_points)
    t0_values = np.zeros(num_points)

    # Calculate t_0 for each h.
    for i, h in enumerate(h_values):
        t0_values[i] = taylor_error_solve_for_t0(h, p, epsilon)

    # Plot the results.
    plt.figure()
    plt.plot(h_values, t0_values, label=f'N = {2*p}, $\epsilon$ = {epsilon}')
    plt.xlabel('$h$')
    plt.ylabel('$t_0$')
    plt.grid(True)
    plt.title(f'Graph of $t_\\min$, in function of $h$, for small Taylor error')
    plt.legend()
    plt.show()


def taylor_error_solve_for_h0(t, p, epsilon):
    """
    Given t and p, solves for h_0 such that F(h_0, t, p) = epsilon.
    This can be solved explicitly.

    Args:
        t (float): A strictly positive number.
        p (int): A positive integer; plays the role of N=2p, where N is the order we stop Taylor
        epsilon (float): A very small positive number.

    Returns:
        float: The value of h_0, or np.nan if no real solution exists.
    """
    C_p = product_term(p)

    # We solve for h from the original equation:
    # F(h,t,p) = epsilon
    # e^((t+h)^2/2) * t^(2p+1) * C_p = epsilon
    # e^((t+h)^2/2) = epsilon / (t^(2p+1) * C_p)
    # (t+h)^2/2 = ln(epsilon) - (2p+1)ln(t) - ln(C_p)
    # t+h = sqrt(2 * [ln(epsilon) - (2p+1)ln(t) - ln(C_p)])
    # h = sqrt(2 * [ln(epsilon) - (2p+1)ln(t) - ln(C_p)]) - t

    try:
        term_in_sqrt = np.log(epsilon) - (2 * p + 1) * np.log(t) - np.log(C_p)
        if term_in_sqrt < 0:
            return np.nan
        h0 = np.sqrt(2 * term_in_sqrt) - t
        return h0
    except ValueError:
        return np.nan


def taylor_error_plot_h0_vs_t(p, t_max, epsilon, num_points=100):
    """
    Draws the graph of h_0 as a function of t.

    Args:
        p (int): A positive integer; plays the role of N=2p, where N is the order we stop Taylor
        t_max (float): The maximum value for t.
        epsilon (float): The target value for the function F.
        num_points (int): The number of points to use for the plot.
    """
    # Create an array of t values.
    t_values = np.linspace(0.01, t_max, num_points)
    h0_values = np.zeros(num_points)

    # Calculate h_0 for each t.
    for i, t in enumerate(t_values):
        h0_values[i] = taylor_error_solve_for_h0(t, p, epsilon)

    # Filter out invalid (NaN) values for plotting.
    valid_indices = ~np.isnan(h0_values)
    t_valid = t_values[valid_indices]
    h0_valid = h0_values[valid_indices]

    plt.figure()
    plt.plot(t_valid, h0_valid, label=f'N = {2*p}, $\epsilon$ = {epsilon}')
    plt.title(f'Graph of maximum $h$, in function of $t_\\min$, for small Taylor error')
    plt.xlabel('$t$')
    plt.ylabel('$h_0$')
    plt.grid(True)
    plt.legend()
    plt.show()


#########################################
#              ASYMPTOTIC EXPANSION ERRORS
#########################################

def alpha_n(n):
    """
    Computes alpha_n, defined as 1 if n=0 and (2n-1)!! otherwise.
    The double factorial is calculated using scipy.special.factorial2.

    Args:
        n (int): A non-negative integer.

    Returns:
        float: The value of alpha_n.
    """
    if n == 0:
        return 1.0
    else:
        return sc.factorial2(2 * n - 1)


def beta_N2_n(N2, n):
    """
    Computes beta_{N_2,n} = (2n+1)...(2n+1+N_2) / (N_2+1)!
    This is equivalent to the product from (2n+1) to (2n+1+N_2)
    divided by the factorial of (N_2+1).

    Args:
        N2 (int): A positive integer.
        n (int): A non-negative integer.

    Returns:
        float: The value of beta_N2_n.
    """
    numerator = 1.0
    for k in range(N2 + 1):
        numerator *= (2 * n + 1 + k)

    denominator = math.factorial(N2 + 1)

    return numerator / denominator


def asymptotic_err_find_N1(h, epsilon):
    """
    Computes the largest positive integer N_1 such that
    4 * (2*N_1 - 1)!! / (h**(2*N_1 + 1) * epsilon) < 1.

    Args:
        h (float): A positive real number.
        epsilon (float): A very small positive real number.

    Returns:
        int: The largest integer N_1 satisfying the condition, or 0 if no solution
             is found within the initial 10 iterations.
    """
    n = 1
    # Initial check for n=1
    try:
        lhs = (4.0 * sc.factorial2(2 * n - 1)) / (h ** (2 * n + 1) * epsilon)
    except OverflowError:
        print("Overflow occurred during initial check, returning 0.")
        return 0

    if lhs > 1:
        # If lhs > 1 for n=1, check up to n=10
        found_solution = False
        print("Value > 1 already occurred for n=1. Checking higher values.")
        for n_test in range(1, 11):
            try:
                lhs = (4.0 * sc.factorial2(2 * n_test - 1)) / (h ** (2 * n_test + 1) * epsilon)
            except OverflowError:
                continue  # If overflow occurs, this test is invalid, continue to next n

            if lhs < 1:
                found_solution = True
                n = n_test
                print("Returning to Value < 1 occurred for n=", n_test, ". Continuing test.")
                break

        if not found_solution:
            print("Value did not become less than 1 within the first 10 iterations. Returning N1=0.")
            return 0
    else:
        # If lhs is already < 1 for n=1, we can start the normal loop from the next n.
        n += 1

    # Continue normally to find the largest N1
    while True:
        try:
            lhs = (4.0 * sc.factorial2(2 * n - 1)) / (h ** (2 * n + 1) * epsilon)
        except OverflowError:
            print("Overflow occurred, returning the previous value of n.")
            return n - 1

        if lhs < 1:
            n += 1
        else:
            return n - 1


def asymptotic_err_compute_tau(N1: int, h: float, epsilon: float) -> float:
    """
    Computes tau based on the updated asymptotic error formula.

    Formula:
    b = (h^(2*N1 + 1) * epsilon) / (2.0 * (2*N1 - 1)!!)
    rhs = 1 / (b - 1)
    tau = 1 - rhs^(1 / (2*N1 + 2))

    Args:
        N1 (int): The expansion order constant.
        h (float): A positive real number (threshold).
        epsilon (float): A very small positive real number (precision target).

    Returns:
        float: The calculated value of tau.
    """
    # Calculate b = (h^(2*N1 + 1) * epsilon) / (2 * (2*N1 - 1)!!)
    # factorial2(2*N1 - 1) computes the double factorial (2n-1)!!
    numerator_b = (h ** (2 * N1 + 1)) * epsilon
    denominator_b = 2.0 * sc.factorial2(2 * N1 - 1)
    b = numerator_b / denominator_b

    # Calculate rhs = 1 / (b - 1)
    # We add a small epsilon to denominator to prevent division by zero
    # if b is exactly 1, though physically b is usually much larger or smaller.
    rhs = 1.0 / (b - 1.0) if b != 1.0 else 1.0 / 1e-18

    # Solve for tau: tau = 1 - rhs**(1/(2*N1+2))
    power = 1.0 / (2 * N1 + 2)

    # Use absolute value for rhs before exponentiation if rhs is negative
    # (which happens if b < 1), then handle the logic accordingly.
    # Note: If rhs is negative, the model assumptions for tau might be invalid.

    tau = 1.0 - rhs ** power
    return tau


def asymptotic_err_find_N2(N1, h, tau, epsilon):
    """
    Given N1 and tau, computes the smallest positive integer N2
    such that the specified sum is less than epsilon using updated formulas.

    Args:
        N1 (int): The integer found in part a).
        h (float): A positive real number.
        tau (float): The value computed in part b).
        epsilon (float): A very small positive real number.

    Returns:
        int: The smallest integer N2 satisfying the condition.
    """
    N2 = 1
    one_minus_tau = 1.0 - tau

    while True:
        total_sum = 0.0

        for n in range(N1 + 1):
            # Updated term formula:
            # term = [ (alpha_n * beta_N2_n) / h^(2n+1) ] * [ 1 + 1 / (1-tau)^(2n + N2 + 2) ]
            coeff = (alpha_n(n) * beta_N2_n(N2, n)) / (h ** (2 * n + 1))
            scaling_factor = 1.0 + (1.0 / (one_minus_tau ** (2 * n + N2 + 2)))

            total_sum += coeff * scaling_factor

        # Updated final_sum formula:
        # final_sum = 2.0 * total_sum * tau^(N2 + 1)
        final_sum = 2.0 * total_sum * (tau ** (N2 + 1))

        if final_sum < epsilon:
            return N2

        N2 += 1

        # Safeguard for convergence
        if N2 > 200:
            print("N2 reached search limit (200). Returning current N2.")
            return 200

if __name__ == "__main__":
    # Define a small number for epsilon.
    EPSILON = 1e-20

    #########################################
    #              TESTING: TAYLOR EXPANSION ERRORS
    #########################################
    # Part a1: Compute t_0 given h and p.
    print("\n--- Step a: Taylor expansion error: "
          "\n--- a1) Computing largest value for t_min given h and p: \n")
    p = 8
    h_a1 = 2.0
    p_a1 = p
    t0 = taylor_error_solve_for_t0(h_a1, p_a1, EPSILON)
    print(f"For h = {h_a1}, p = {p_a1}, and epsilon = {EPSILON}, t_min is: {t0:.15f}")
    # Part a2: Draw the graph of t_0 vs h.
    print("\n--- a2) Given p, plotting the largest value for t_min as a function of h... \n")
    h_max_a2 = 35.0
    taylor_error_plot_t0_vs_h(p_a1, h_max_a2, EPSILON)
    # Part a3: Compute h_0 given t and p.
    print("\n--- a3) Computing largest value for h given t_min and p: \n")
    t_a3 = 0.1
    p_a3 = p
    h0 = taylor_error_solve_for_h0(t_a3, p_a3, EPSILON)
    print(f"For t = {t_a3}, p = {p_a3}, and epsilon = {EPSILON}, h_0 is: {h0:.15f}")
    # Part a4: Draw the graph of h_0 vs t.
    t_max_a4 = 1.0
    print("\n--- a4) Given p, plotting the largest value for h as a function of t_min... \n")
    taylor_error_plot_h0_vs_t(p_a3, t_max_a4, EPSILON)

    #########################################
    #              TESTING: ASYMPTOTIC EXPANSION ERRORS
    #########################################
    # Define the input values.
    h_val = 35.0

    # Part b1)
    print("\n--- Step b: asymptotic expansion error: "
          "\n--- b1) Finding a maximum value for N_1:")
    N1 = asymptotic_err_find_N1(h_val, EPSILON)
    print(f"\nThe largest positive integer N_1 is: {N1}")

    # Part b2)
    print("\n--- b2) Finding a maximum value for tau:")
    N_1_max=17
    N1 = min(N1, N_1_max)
    tau = asymptotic_err_compute_tau(N1, h_val, EPSILON)
    print(f"\nFor N_1={N1}, the maximum value of tau is: {tau:.25f}")

    # Part b3)
    print("\n--- b3) Finding a minimal value for N_2:")
    tau_max = 0.1
    final_tau = min(0.1, tau)
    N2 = asymptotic_err_find_N2(N1, h_val, final_tau, EPSILON)
    print(f"\nFor N_1={N1} and tau={final_tau}, the smallest positive integer N_2 is: {N2}")