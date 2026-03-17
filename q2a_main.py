#!/usr/bin/env python3
"""
q2a_fully_manual.py

Q2A: Portfolio Optimization - Augmented Lagrangian (FULLY MANUAL IMPLEMENTATION)
  min_x  x^T Sigma x
  s.t.   sum(x) = 1, x >= 0, mu^T x >= r_target

Complete from-scratch implementation showing all mathematical steps:
- Gradient computation
- Projected gradient descent with backtracking
- Augmented Lagrangian updates
- No external optimization libraries used
"""

import time
import numpy as np
import matplotlib.pyplot as plt

try:
    from scipy.optimize import minimize
    SCIPY_AVAILABLE = True
except:
    SCIPY_AVAILABLE = False

# -------------------------
# Utilities
# -------------------------
def make_pos_def(n, seed=0):
    """Generate a random positive definite covariance matrix."""
    rng = np.random.RandomState(seed)
    A = rng.randn(n, n)
    return A.T @ A + 0.1 * np.eye(n)

def project_simplex(v):
    """
    Project vector v onto the probability simplex {x: x>=0, sum(x)=1}.
    Algorithm: Sort and find threshold θ such that (v - θ)₊ sums to 1.
    """
    n = len(v)
    u = np.sort(v)[::-1]  # Sort descending
    cssv = np.cumsum(u)
    rho = -1
    for j in range(n):
        theta_j = (cssv[j] - 1.0) / (j + 1.0)
        if u[j] - theta_j > 0:
            rho = j
    if rho == -1:
        return np.ones(n) / n
    theta = (cssv[rho] - 1.0) / (rho + 1.0)
    return np.maximum(v - theta, 0.0)

# -------------------------
# Augmented Lagrangian Method (FULLY MANUAL)
# -------------------------
def augmented_lagrangian_manual(Sigma, mu, r_target,
                                 x0=None,
                                 max_outer=20,
                                 max_inner=1000,
                                 rho0=1.0,
                                 rho_mul=10.0,
                                 rho_max=1e6,
                                 tol_outer=1e-6,
                                 tol_inner=1e-5,
                                 verbose=True):
    """
    Augmented Lagrangian method with fully manual implementation.
    
    Mathematical formulation:
    -------------------------
    Augmented Lagrangian function:
        L_ρ(x, λ) = f(x) + λ·g(x) + (ρ/2)·[max(0, g(x))]²
    
    where:
        f(x) = x^T Σ x              (objective: portfolio variance)
        g(x) = r_target - μ^T x     (constraint: want g(x) ≤ 0)
        λ ≥ 0                       (Lagrange multiplier)
        ρ > 0                       (penalty parameter)
    
    Gradient of AL function:
        ∇L_ρ(x, λ) = ∇f(x) + [λ + ρ·max(0, g(x))]·∇g(x)
                   = 2Σx - [λ + ρ·max(0, g(x))]·μ
    
    Inner loop (fixed λ, ρ):
        Minimize L_ρ(x, λ) subject to x ∈ Δ (simplex)
        Using: Projected Gradient Descent with Armijo line search
    
    Outer loop:
        Update λ ← max(0, λ + ρ·g(x))     (dual ascent)
        Update ρ ← min(β·ρ, ρ_max)        (penalty increase)
    """
    n = Sigma.shape[0]
    
    # Initialize
    if x0 is None:
        rng = np.random.RandomState(42)
        x = np.random.rand(n)
        x = x / x.sum()
    else:
        x = x0.copy()
    
    lam = 0.0  # Lagrange multiplier (dual variable)
    rho = float(rho0)  # Penalty parameter
    
    # History tracking
    history = {
        "outer": [], "obj": [], "mu_x": [], "g_x": [], 
        "constraint_viol": [], "lambda": [], "rho": [],
        "grad_norm": [], "inner_iters": []
    }
    
    if verbose:
        print("Mathematical Details:")
        print("  AL function: L(x,λ,ρ) = xᵀΣx + λ·g(x) + (ρ/2)·[max(0,g(x))]²")
        print("  Gradient: ∇L = 2Σx - [λ + ρ·max(0,g)]·μ")
        print("  Inner: Projected gradient descent with Armijo backtracking")
        print("  Outer: λ ← max(0, λ+ρg), ρ ← 10ρ\n")
        
        print(f"{'Iter':<6} {'f(x)':<13} {'μᵀx':<13} {'g(x)':<12} {'Viol':<11} {'||∇L||':<11} {'λ':<11} {'ρ':<10} {'Inner':<6}")
        print("-" * 105)
    
    for outer in range(max_outer):
        # ==========================================
        # INNER LOOP: Minimize AL function
        # ==========================================
        
        def compute_al_value(x_curr):
            """Compute AL function value."""
            f = x_curr @ (Sigma @ x_curr)
            mu_x = mu @ x_curr
            g = r_target - mu_x
            
            if g > 0:  # Constraint violated
                return f + lam * g + 0.5 * rho * g**2
            else:  # Constraint satisfied
                return f + lam * g
        
        def compute_al_gradient(x_curr):
            """
            Compute gradient of AL function.
            
            Mathematical derivation:
            ∂f/∂x = 2Σx
            ∂g/∂x = -μ
            ∂L/∂x = 2Σx + [λ + ρ·max(0,g)]·(-μ)
            """
            grad_f = 2.0 * (Sigma @ x_curr)
            mu_x = mu @ x_curr
            g = r_target - mu_x
            
            if g > 0:  # Constraint violated
                grad_penalty = (lam + rho * g) * (-mu)
            else:  # Constraint satisfied (only multiplier term)
                grad_penalty = lam * (-mu)
            
            return grad_f + grad_penalty
        
        # Projected Gradient Descent with Armijo line search
        inner_iter = 0
        alpha = 1.0  # Initial step size
        
        # Adaptive tolerance: tighter as penalty grows
        inner_tol = tol_inner * max(0.1, min(1.0, 100.0 / rho))
        
        for inner in range(max_inner):
            grad = compute_al_gradient(x)
            
            # Compute projected gradient norm (proper measure for constrained)
            x_trial = x - grad
            x_proj = project_simplex(x_trial)
            proj_grad_norm = np.linalg.norm(x - x_proj)
            
            # Check inner convergence using projected gradient
            if proj_grad_norm < inner_tol:
                break
            
            # === ARMIJO BACKTRACKING LINE SEARCH ===
            # Find step size α such that:
            # L(x - α∇L) ≤ L(x) - σ·α·||∇L||²  (sufficient decrease)
            
            c1 = 0.0001  # Armijo constant
            beta = 0.5   # Backtracking factor
            max_ls = 30  # Max line search iterations
            
            L_old = compute_al_value(x)
            
            # Adaptive initial step: increase if previous step worked
            if inner > 0 and inner_iter < max_inner - 1:
                alpha = min(alpha * 1.5, 10.0)
            
            for ls_iter in range(max_ls):
                # Take gradient step and project onto simplex
                x_trial = x - alpha * grad
                x_new = project_simplex(x_trial)
                
                L_new = compute_al_value(x_new)
                
                # Sufficient decrease condition
                # Use actual step direction after projection
                actual_step = x_new - x
                expected_decrease = c1 * np.dot(grad, actual_step)
                
                if L_new <= L_old + expected_decrease:
                    # Accept step
                    x = x_new
                    break
                
                # Reduce step size
                alpha *= beta
            else:
                # Line search failed, take minimal projected step
                x_trial = x - 1e-6 * grad
                x_new = project_simplex(x_trial)
                if np.linalg.norm(x_new - x) > 1e-12:
                    x = x_new
            
            inner_iter += 1
            
            # Check if stuck
            if inner_iter > 10 and np.linalg.norm(x - x_new) < 1e-10:
                break
        
        # ==========================================
        # COMPUTE METRICS AFTER INNER LOOP
        # ==========================================
        
        f = x @ (Sigma @ x)
        mu_x = mu @ x
        g = r_target - mu_x
        viol = max(0, g)
        grad_final = compute_al_gradient(x)
        grad_norm_final = np.linalg.norm(grad_final)
        
        # Compute KKT residual (projected gradient norm)
        # This is the proper convergence measure for constrained problems
        x_trial = x - grad_final
        x_proj = project_simplex(x_trial)
        kkt_residual = np.linalg.norm(x - x_proj)
        
        # Store history
        history["outer"].append(outer)
        history["obj"].append(f)
        history["mu_x"].append(mu_x)
        history["g_x"].append(g)
        history["constraint_viol"].append(viol)
        history["lambda"].append(lam)
        history["rho"].append(rho)
        history["grad_norm"].append(grad_norm_final)
        history["inner_iters"].append(inner_iter)
        
        if verbose:
            print(f"{outer:<6d} {f:<13.6e} {mu_x:<13.6e} {g:<12.3e} {viol:<11.3e} {grad_norm_final:<11.3e} {lam:<11.3e} {rho:<10.2e} {inner_iter:<6d}")
        
        # ==========================================
        # CHECK CONVERGENCE
        # ==========================================
        
        # Use KKT residual as primary convergence measure
        converged = (viol < tol_outer and kkt_residual < tol_inner)
        
        if converged and outer >= 3:
            # Also check stability
            recent_obj_change = abs(history["obj"][-1] - history["obj"][-2])
            if recent_obj_change < 1e-7:
                if verbose:
                    print(f"\n✓ Converged at iteration {outer}!")
                    print(f"  Constraint violation: {viol:.3e} < {tol_outer:.3e}")
                    print(f"  KKT residual: {kkt_residual:.3e} < {tol_inner:.3e}")
                    print(f"  Objective change: {recent_obj_change:.3e}")
                break
        
        # Additional stopping: detect oscillation around optimum
        if outer >= 10:
            # Check if objective oscillating in small range
            recent_objs = history["obj"][-5:]
            obj_range = max(recent_objs) - min(recent_objs)
            obj_mean = np.mean(recent_objs)
            
            # Check if constraints consistently satisfied
            recent_viols = history["constraint_viol"][-5:]
            max_recent_viol = max(recent_viols)
            
            if obj_range < 1e-5 * obj_mean and max_recent_viol < tol_outer:
                if verbose:
                    print(f"\n✓ Converged at iteration {outer} (oscillation stabilized)!")
                    print(f"  Objective oscillation: {obj_range:.3e} (< {1e-5 * obj_mean:.3e})")
                    print(f"  Max recent violation: {max_recent_viol:.3e} < {tol_outer:.3e}")
                    print(f"  Solution is near-optimal with satisfied constraints")
                converged = True
                break
        
        # ==========================================
        # OUTER LOOP UPDATES
        # ==========================================
        
        # === MULTIPLIER UPDATE (Dual Ascent) ===
        # λ^{k+1} = max(0, λ^k + ρ^k · g(x^k))
        # IMPORTANT: This is ALWAYS applied, not just when g > 0
        # If g < 0, then λ + ρg decreases, possibly to 0
        
        lam_old = lam
        lam = max(0.0, lam + rho * g)
        if verbose and outer == 0:
            print(f"\n  [Update] λ: {lam_old:.6f} → {lam:.6f} (step: {rho * g:.6f})")
        
        # === PENALTY PARAMETER UPDATE ===
        # ρ^{k+1} = min(β · ρ^k, ρ_max)
        # Increase penalty if constraint not sufficiently improved
        
        rho_old = rho
        if viol > 0.25 * tol_outer:
            rho = min(rho * rho_mul, rho_max)
            if verbose and outer == 0:
                print(f"  [Update] ρ: {rho_old:.2e} → {rho:.2e} (multiplied by {rho_mul})\n")
    
    results = {
        "x": x,
        "obj": f,
        "mu_x": mu_x,
        "g_x": g,
        "constraint_violation": viol,
        "lambda": lam,
        "rho": rho,
        "grad_norm": grad_norm_final,
        "history": history,
        "converged": converged,
        "outer_iters": outer + 1
    }
    
    return results

# -------------------------
# SLSQP Reference (for verification only)
# -------------------------
def solve_with_slsqp(Sigma, mu, r_target, x0=None):
    """Reference solution using SLSQP (for verification only)."""
    if not SCIPY_AVAILABLE:
        return None
    
    n = Sigma.shape[0]
    if x0 is None:
        x0 = np.ones(n) / n
    
    def objective(x):
        return float(x @ (Sigma @ x))
    
    def gradient(x):
        return 2.0 * (Sigma @ x)
    
    constraints = [
        {'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0},
        {'type': 'ineq', 'fun': lambda x: (mu @ x) - r_target}
    ]
    
    bounds = [(0.0, 1.0) for _ in range(n)]
    
    res = minimize(objective, x0, method='SLSQP', jac=gradient,
                   bounds=bounds, constraints=constraints,
                   options={'ftol': 1e-9, 'maxiter': 1000})
    
    return res

# -------------------------
# Main
# -------------------------
def main():
    print("=" * 100)
    print("Q2A: Portfolio Optimization - Augmented Lagrangian Method")
    print("AIT 203 Optimization Project")
    print("=" * 100)
    
    # Problem setup
    seed = 0
    n = 10
    np.random.seed(seed)
    
    print(f"\nProblem Formulation:")
    print(f"  minimize    f(x) = xᵀΣx           (portfolio variance)")
    print(f"  subject to  g(x) = r_min - μᵀx ≤ 0 (return requirement)")
    print(f"              Σxᵢ = 1                (budget)")
    print(f"              xᵢ ≥ 0                 (no short selling)")
    
    print(f"\nProblem Data:")
    print(f"  n = {n} assets")
    print(f"  Random seed = {seed}")
    
    # Generate data
    Sigma = make_pos_def(n, seed=seed)
    rng = np.random.RandomState(seed)
    mu = 0.05 + 0.15 * rng.rand(n)
    r_target = mu.mean() + 0.02
    
    print(f"  Expected returns: μ ∈ [{mu.min():.4f}, {mu.max():.4f}]")
    print(f"  Target return: r_min = {r_target:.6f}")
    print(f"  Covariance condition number: κ(Σ) = {np.linalg.cond(Sigma):.2e}")
    
    print("\n" + "=" * 100)

    
    t0 = time.time()
    res = augmented_lagrangian_manual(
        Sigma, mu, r_target,
        x0=None,
        max_outer=30,
        max_inner=2000,
        rho0=1.0,
        rho_mul=10.0,
        rho_max=1e6,
        tol_outer=1e-6,
        tol_inner=1e-4,
        verbose=True
    )
    t1 = time.time()
    
    # Print results
    print("\n" + "=" * 100)
    print("RESULTS")
    print("=" * 100)
    
    x_al = res['x']
    
    print(f"\nOptimal Portfolio:")
    print(f"  {'Asset':<8} {'Weight':<12} {'Return':<12} {'Contribution':<12}")
    print(f"  {'-'*50}")
    for i in range(n):
        if x_al[i] > 0.001:
            contrib = x_al[i] * mu[i]
            print(f"  {i:<8d} {x_al[i]:<12.6f} {mu[i]:<12.4f} {contrib:<12.6f}")
    print(f"  {'-'*50}")
    print(f"  {'Total':<8} {x_al.sum():<12.6f} {'':<12} {mu @ x_al:<12.6f}")
    
    print(f"\nSolution Quality:")
    print(f"  Objective (variance):  f(x*) = {res['obj']:.8f}")
    print(f"  Portfolio return:      μᵀx* = {res['mu_x']:.8f}")
    print(f"  Required return:       r_min = {r_target:.6f}")
    print(f"  Surplus:               Δr = {res['mu_x'] - r_target:.3e}")
    print(f"  Constraint function:   g(x*) = {res['g_x']:.3e}")
    print(f"  Violation:             max(0,g) = {res['constraint_violation']:.3e}")
    
    print(f"\nFeasibility Check:")
    sum_x = x_al.sum()
    min_x = x_al.min()
    print(f"  Budget (Σx = 1):       {sum_x:.12f}  {'✓' if abs(sum_x - 1) < 1e-8 else '✗'}")
    print(f"  Non-negativity (x≥0):  min = {min_x:.3e}  {'✓' if min_x >= -1e-8 else '✗'}")
    print(f"  Return (μᵀx ≥ r):      {'✓' if res['mu_x'] >= r_target - 1e-6 else '✗'}")
    
    print(f"\nAlgorithm Performance:")
    print(f"  Status:                {'✓ Converged' if res['converged'] else '✗ Max iterations'}")
    print(f"  Outer iterations:      {res['outer_iters']}")
    print(f"  Total inner iterations: {sum(res['history']['inner_iters'])}")
    print(f"  Final multiplier:      λ* = {res['lambda']:.6f}")
    print(f"  Final penalty:         ρ* = {res['rho']:.2e}")
    print(f"  Final gradient norm:   ||∇L|| = {res['grad_norm']:.3e}")
    print(f"  Runtime:               {t1 - t0:.3f} seconds")
    
    # Verify with SLSQP
    if SCIPY_AVAILABLE:
        print("\n" + "=" * 100)
        print("VERIFICATION (Using scipy.optimize.minimize as reference)")
        print("=" * 100)
        
        t2 = time.time()
        slsqp_res = solve_with_slsqp(Sigma, mu, r_target)
        t3 = time.time()
        
        if slsqp_res is not None:
            x_slsqp = slsqp_res.x
            obj_slsqp = slsqp_res.fun
            mu_x_slsqp = mu @ x_slsqp
            
            print(f"  SLSQP objective:       {obj_slsqp:.8f}")
            print(f"  SLSQP return:          {mu_x_slsqp:.8f}")
            print(f"  SLSQP runtime:         {t3 - t2:.3f} seconds")
            
            rel_diff = abs(res['obj'] - obj_slsqp) / max(abs(obj_slsqp), 1e-10)
            print(f"\n  Comparison:")
            print(f"    Objective difference:  {rel_diff:.3e} ({rel_diff*100:.4f}%)")
            print(f"    Return difference:     {abs(res['mu_x'] - mu_x_slsqp):.3e}")
            print(f"    Max weight difference: {np.max(np.abs(x_al - x_slsqp)):.3e}")
            
            if rel_diff < 1e-3:
                print(f"    Result: ✓ Manual implementation matches reference solver")
            else:
                print(f"    Result: ⚠ Solutions differ (may need more iterations)")
    
    # Generate plots
    print("\n" + "=" * 100)
    print("Generating Plots...")
    print("=" * 100)
    
    hist = res['history']
    
    # Convergence plots
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    # Constraint violation
    axes[0, 0].semilogy(hist["outer"], [max(v, 1e-16) for v in hist["constraint_viol"]],
                        'ro-', linewidth=2.5, markersize=7, label='max(0, g(x))')
    axes[0, 0].axhline(y=1e-6, color='g', linestyle='--', linewidth=2, label='Tolerance')
    axes[0, 0].set_xlabel('Iteration', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Constraint Violation', fontsize=12, fontweight='bold')
    axes[0, 0].set_title('Constraint Satisfaction', fontsize=13, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Objective
    axes[0, 1].plot(hist["outer"], hist["obj"], 'bs-', linewidth=2.5, markersize=7)
    axes[0, 1].set_xlabel('Iteration', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('f(x)', fontsize=12, fontweight='bold')
    axes[0, 1].set_title('Objective Function', fontsize=13, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Gradient norm
    axes[0, 2].semilogy(hist["outer"], hist["grad_norm"], 'mo-', linewidth=2.5, markersize=7)
    axes[0, 2].set_xlabel('Iteration', fontsize=12, fontweight='bold')
    axes[0, 2].set_ylabel('||∇L||', fontsize=12, fontweight='bold')
    axes[0, 2].set_title('AL Gradient Norm', fontsize=13, fontweight='bold')
    axes[0, 2].grid(True, alpha=0.3)
    
    # Penalty parameter
    axes[1, 0].semilogy(hist["outer"], hist["rho"], 'g^-', linewidth=2.5, markersize=7)
    axes[1, 0].set_xlabel('Iteration', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('ρ', fontsize=12, fontweight='bold')
    axes[1, 0].set_title('Penalty Parameter', fontsize=13, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Multiplier
    axes[1, 1].plot(hist["outer"], hist["lambda"], 'md-', linewidth=2.5, markersize=7)
    axes[1, 1].set_xlabel('Iteration', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('λ', fontsize=12, fontweight='bold')
    axes[1, 1].set_title('Lagrange Multiplier', fontsize=13, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Inner iterations
    axes[1, 2].bar(hist["outer"], hist["inner_iters"], color='orange', alpha=0.7, edgecolor='darkorange', linewidth=1.5)
    axes[1, 2].set_xlabel('Iteration', fontsize=12, fontweight='bold')
    axes[1, 2].set_ylabel('Inner Iterations', fontsize=12, fontweight='bold')
    axes[1, 2].set_title('Inner Loop Effort', fontsize=13, fontweight='bold')
    axes[1, 2].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('manual_al_convergence.png', dpi=300, bbox_inches='tight')
    print("  ✓ Saved: manual_al_convergence.png")
    plt.close()
    
    # Portfolio weights
    if SCIPY_AVAILABLE and slsqp_res is not None:
        fig, ax = plt.subplots(figsize=(12, 6))
        indices = np.arange(n)
        width = 0.35
        
        ax.bar(indices - width/2, x_al, width, label='Manual AL',
               alpha=0.85, color='steelblue', edgecolor='navy', linewidth=1.5)
        ax.bar(indices + width/2, x_slsqp, width, label='Reference (SLSQP)',
               alpha=0.85, color='coral', edgecolor='darkred', linewidth=1.5)
        
        ax.set_xlabel('Asset', fontsize=13, fontweight='bold')
        ax.set_ylabel('Weight', fontsize=13, fontweight='bold')
        ax.set_title('Portfolio Weights Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(indices)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('manual_al_weights.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: manual_al_weights.png")
        plt.close()
    
    print("\n" + "=" * 100)
    print("✓ Completed Successfully!")
    print("=" * 100)
    

if __name__ == "__main__":
    main()