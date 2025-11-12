import numpy as np
import time
import matplotlib.pyplot as plt
import logging
from typing import Tuple, Callable, Dict, List


class BilevelProblem:
    """
    Bilevel optimization problem:
    min_x Φ(x) := f(x, y*(x))
    s.t. y*(x) ∈ argmin_y g(x, y)
    
    where g(x, y) is quadratic and strongly convex in y
    and Φ(x) is strongly convex in x
    """
    def __init__(self, dim_x: int = 2, dim_y: int = 2, seed: int = 42):
        np.random.seed(seed)
        self.dim_x = dim_x
        self.dim_y = dim_y
        
        # Generate matrices for quadratic lower-level problem
        # g(x, y) = 1/2 y^T Q_yy y + y^T Q_xy x + q_y^T y
        self.Q_yy = self._generate_spd_matrix(dim_y)  # Strongly convex in y
        self.Q_xy = np.random.randn(dim_y, dim_x) * 0.5  # Cross terms (moderate scale)
        # self.q_y = np.random.randn(dim_y) * 0.3  # Linear term in y
        self.q_y = np.zeros(dim_y)  # No linear term in y for stability
        
        # Upper-level function: f(x, y) = 1/2 ||Ax + By - c||^2
        self.A = np.random.randn(dim_y, dim_x) * 2.0  # Entries are scaled by 0.5
        self.B = np.random.randn(dim_y, dim_y) * 1.2  # Entries are scaled by 0.2
        self.c = np.random.randn(dim_y) * 0.5         # Entries are scaled by 0.1
        
        # Ensure Φ(x) is strongly convex
        self._ensure_strong_convexity_Phi()
        
        # Store optimal solution for comparison
        self.x_opt = None
        self.y_opt = None
        
    def _generate_spd_matrix(self, n: int) -> np.ndarray:
        """Generate a symmetric positive definite matrix"""
        M = np.random.randn(n, n)
        S = (M + M.T) / 2
        
        try:
            min_eig = np.min(np.linalg.eigvalsh(S))
        except np.linalg.LinAlgError:
            # Handle rare cases where eigvalsh might fail
            min_eig = np.min(np.linalg.eigvals(S).real)

        # Add a shift to ensure PD
        min_eig_target = 0.1
        shift = max(min_eig_target, min_eig_target - min_eig)

        # Add the positive diagonal matrix (shift * I)
        S_pd = S + shift * np.eye(n)
        
        return S_pd
    
    def _ensure_strong_convexity_Phi(self) -> None:
        """Ensure Φ(x) is strongly convex by modifying A if necessary"""
        # Compute the effective matrix M = A - B Q_yy^(-1) Q_xy
        Q_yy_inv_Q_xy = np.linalg.solve(self.Q_yy, self.Q_xy)
        M = self.A - self.B @ Q_yy_inv_Q_xy
        
        # Compute the eigenvalues of MᵀM (the Hessian of Φ(x))
        eigenvals = np.linalg.eigvals(M.T @ M)
        min_eigenval = np.min(eigenvals)
        
        # Ensure minimum eigenvalue is at least 0.1 for strong convexity
        target_min_eigenval = 0.1
        
        if min_eigenval < target_min_eigenval:
            # Add regularization to A: A_new = A + αI where α = sqrt(target_min_eigenval - min_eigenval)
            alpha = np.sqrt(target_min_eigenval - min_eigenval)
            self.A = self.A + alpha * np.eye(self.dim_x)
            print(f"Added regularization {alpha:.6f} to A to ensure strong convexity")
            print(f"Original min eigenvalue: {min_eigenval:.6f}, Target: {target_min_eigenval:.6f}")
        else:
            print(f"Φ(x) is already strongly convex with min eigenvalue: {min_eigenval:.6f}")
    
    def g(self, x: np.ndarray, y: np.ndarray) -> float:
        """Lower-level objective function"""
        return 0.5 * y.T @ self.Q_yy @ y + y.T @ self.Q_xy @ x + self.q_y.T @ y
    
    def grad_y_g(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Gradient of g w.r.t. y"""
        return self.Q_yy @ y + self.Q_xy @ x + self.q_y
    
    def grad_x_g(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Gradient of g w.r.t. x"""
        return self.Q_xy.T @ y
    
    def grad_xy_g(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Gradient of g w.r.t. x then y (∂²g/∂x∂y)"""
        return self.Q_xy
    
    def grad_yy_g(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Hessian of g w.r.t. y"""
        return self.Q_yy
    
    def f(self, x: np.ndarray, y: np.ndarray) -> float:
        """Upper-level objective function"""
        residual = self.A @ x + self.B @ y - self.c
        return 0.5 * np.sum(residual ** 2)
    
    def grad_x_f(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Gradient of f w.r.t. x"""
        residual = self.A @ x + self.B @ y - self.c
        return self.A.T @ residual
    
    def grad_y_f(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Gradient of f w.r.t. y"""
        residual = self.A @ x + self.B @ y - self.c
        return self.B.T @ residual
    
    def y_star(self, x: np.ndarray) -> np.ndarray:
        """Analytical solution of lower-level problem y*(x)"""
        # Since g is quadratic: ∇_y g(x, y) = Q_yy y + Q_xy x + q_y = 0
        # Therefore: y* = -Q_yy^(-1) (Q_xy x + q_y)
        return -np.linalg.solve(self.Q_yy, self.Q_xy @ x + self.q_y)
    
    def Phi(self, x: np.ndarray) -> float:
        """Hyper-objective function Φ(x) = f(x, y*(x))"""
        y = self.y_star(x)
        return self.f(x, y)
    
    def grad_Phi(self, x: np.ndarray) -> np.ndarray:
        """Exact hyper-gradient using implicit function theorem"""
        y = self.y_star(x)
        
        # ∇_x f(x, y*(x))
        grad_f_x = self.grad_x_f(x, y)
        
        # ∇_y f(x, y*(x))
        grad_f_y = self.grad_y_f(x, y)
        
        # ∇_x y*(x) = -[∇_xy g(x, y)] [∇_yy g(x, y)]^(-1)
        grad_y_star = -np.linalg.solve(self.Q_yy, self.Q_xy).T
        
        # Hyper-gradient: ∇_x Φ(x) = ∇_x f + ∇_x y* ∇_y f
        return grad_f_x + grad_y_star @ grad_f_y
    
    def find_optimal_solution(self) -> Tuple[np.ndarray, np.ndarray]:
        """Find the optimal solution by solving ∇_x Φ(x) = 0"""
        # The optimal solution satisfies ∇_x Φ(x) = 0
        # Using the hyper-gradient formula: ∇_x Φ(x) = ∇_x f + ∇_x y* ∇_y f
        
        # Since we have quadratic functions, we can solve analytically
        # Φ(x) = f(x, y*(x)) where y*(x) = -Q_yy^(-1) (Q_xy x + q_y)
        
        # Substituting y*(x) into f(x,y) and simplifying, we get:
        # Φ(x) = 1/2 (A x + B y*(x) - c)^T (A x + B y*(x) - c)
        # where y*(x) = -Q_yy^(-1) (Q_xy x + q_y)
        
        # Let M = A - B Q_yy^(-1) Q_xy and b = -B Q_yy^(-1) q_y - c
        # Then: Φ(x) = 1/2 (M x + b)^T (M x + b)
        
        # The gradient is: ∇_x Φ(x) = M^T (M x + b)
        # Setting ∇_x Φ(x) = 0 gives us: M^T M x + M^T b = 0
        
        # Compute the effective matrix and vector
        Q_yy_inv_Q_xy = np.linalg.solve(self.Q_yy, self.Q_xy)
        Q_yy_inv_q_y = np.linalg.solve(self.Q_yy, self.q_y)
        
        M = self.A - self.B @ Q_yy_inv_Q_xy
        b = -self.B @ Q_yy_inv_q_y - self.c
        
        H = M.T @ M  # Hessian of Φ(x)
        g = M.T @ b  # Gradient term
        
        # Solve H x_opt = -g for x_opt
        self.x_opt = np.linalg.solve(H, -g)
        self.y_opt = self.y_star(self.x_opt)
        
        return self.x_opt, self.y_opt


class DoubleLoopAlgorithm:
    """Double-loop algorithm with accurate inner loop solution"""
    
    def __init__(self, problem: BilevelProblem, alpha: float = 0.01, beta: float = 0.1, 
                 epsilon: float = 1e-6, max_inner_iter: int = 1000):
        self.problem = problem
        self.alpha = alpha  # Outer loop step size
        self.beta = beta    # Inner loop step size
        self.epsilon = epsilon  # Inner convergence tolerance
        self.max_inner_iter = max_inner_iter
        self.y = None  # Warm start variable for y
    
    
    def solve_with_accuracy(self, x0: np.ndarray, target_error: float, max_outer_iter: int = 2000, 
                         log_file: str = None) -> Dict:
        """Solve until error reaches target or max iterations"""
        x = x0.copy()
        history = {'x': [], 'Phi': [], 'time': []}
        start_time = time.time()
        
        # Set up logging
        logger = None
        if log_file:
            logging.basicConfig(filename=log_file, level=logging.INFO, 
                              format='%(asctime)s - %(levelname)s - %(message)s')
            logger = logging.getLogger(__name__)
            logger.info(f"DoubleLoopAlgorithm started with alpha={self.alpha}, beta={self.beta}, epsilon={self.epsilon}")
        
        # Get optimal solution for error calculation
        x_opt, _ = self.problem.find_optimal_solution()
        
        # Initialize y with warm start if available, otherwise use zeros
        if self.y is None:
            self.y = np.zeros(self.problem.dim_y)
        
        for k in range(max_outer_iter):
            # Inner loop: solve for y*(x_k) using gradient descent with warm start
            y = self.y.copy()  # Use warm start from previous iteration
            
            for inner_iter in range(self.max_inner_iter):
                grad = self.problem.grad_y_g(x, y)
                y_new = y - self.beta * grad
                
                # Check for convergence issues
                if np.any(np.isnan(y_new)) or np.any(np.isinf(y_new)):
                    if logger:
                        logger.error(f"NaN or Inf detected in y at iteration {k}, inner iteration {inner_iter}")
                    raise ValueError(f"Numerical instability detected: NaN or Inf in y")
                
                # Check convergence
                if np.linalg.norm(y_new - y) < self.epsilon:
                    break
                    
                y = y_new
            
            # Store the converged y for next warm start
            self.y = y.copy()
            
            # Compute hyper-gradient using the converged y
            grad_Phi = self.compute_hyper_gradient(x, y)
            
            # Check for issues in gradient
            if np.any(np.isnan(grad_Phi)) or np.any(np.isinf(grad_Phi)):
                if logger:
                    logger.error(f"NaN or Inf detected in gradient at iteration {k}")
                raise ValueError(f"Numerical instability detected: NaN or Inf in gradient")
            
            # Outer loop update
            x = x - self.alpha * grad_Phi
            
            # Check for issues in x
            if np.any(np.isnan(x)) or np.any(np.isinf(x)):
                if logger:
                    logger.error(f"NaN or Inf detected in x at iteration {k}")
                raise ValueError(f"Numerical instability detected: NaN or Inf in x")
            
            # Store history
            history['x'].append(x.copy())
            history['Phi'].append(self.problem.Phi(x))
            history['time'].append(time.time() - start_time)
            
            # Log progress
            if logger and k % 10 == 0:  # Log every 10 iterations
                current_error = np.linalg.norm(x - x_opt)
                logger.info(f"Iteration {k}: error={current_error:.6e}, Phi={self.problem.Phi(x):.6e}")
            
            # Check if target error is reached
            current_error = np.linalg.norm(x - x_opt)
            if current_error <= target_error:
                if logger:
                    logger.info(f"Target error {target_error:.6e} reached at iteration {k}")
                break
        
        if logger:
            logger.info("DoubleLoopAlgorithm completed successfully")
        
        return history
    
    def compute_hyper_gradient(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute hyper-gradient using implicit function theorem"""
        grad_f_x = self.problem.grad_x_f(x, y)
        grad_f_y = self.problem.grad_y_f(x, y)
        
        # ∇_x y*(x) ≈ -[∇_xy g(x, y)] [∇_yy g(x, y)]^(-1)
        grad_y_star = -np.linalg.solve(self.problem.Q_yy, self.problem.Q_xy).T
        
        return grad_f_x + grad_y_star @ grad_f_y


class SingleLoopAlgorithm:
    """Single-loop algorithm with simultaneous updates"""
    
    def __init__(self, problem: BilevelProblem, alpha: float = 0.01, beta: float = 0.1):
        self.problem = problem
        self.alpha = alpha  # Outer loop step size
        self.beta = beta    # Inner loop step size
        self.y = None  # Warm start variable for y
    
    def solve_with_accuracy(self, x0: np.ndarray, target_error: float, max_outer_iter: int = 2000,
                         log_file: str = None, y0: np.ndarray = None) -> Dict:
        """Solve until error reaches target or max iterations"""
        x = x0.copy()
        history = {'x': [], 'Phi': [], 'time': []}
        start_time = time.time()
        
        # Set up logging
        logger = None
        if log_file:
            logging.basicConfig(filename=log_file, level=logging.INFO, 
                              format='%(asctime)s - %(levelname)s - %(message)s')
            logger = logging.getLogger(__name__)
            logger.info(f"SingleLoopAlgorithm started with alpha={self.alpha}, beta={self.beta}")
        
        # Get optimal solution for error calculation
        x_opt, _ = self.problem.find_optimal_solution()
        
        # Initialize y with provided y0 if available, otherwise use warm start or zeros
        if y0 is not None:
            y = y0.copy()
        elif self.y is not None:
            y = self.y.copy()
        else:
            y = np.zeros(self.problem.dim_y)
        
        for k in range(max_outer_iter):
            # Inner loop update (crude approximation)
            grad_y = self.problem.grad_y_g(x, y)
            y = y - self.beta * grad_y
            
            # Check for convergence issues
            if np.any(np.isnan(y)) or np.any(np.isinf(y)):
                if logger:
                    logger.error(f"NaN or Inf detected in y at iteration {k}")
                raise ValueError(f"Numerical instability detected: NaN or Inf in y")
            
            # Outer loop update using current y approximation
            grad_Phi = self.compute_hyper_gradient(x, y)
            
            # Check for issues in gradient
            if np.any(np.isnan(grad_Phi)) or np.any(np.isinf(grad_Phi)):
                if logger:
                    logger.error(f"NaN or Inf detected in gradient at iteration {k}")
                raise ValueError(f"Numerical instability detected: NaN or Inf in gradient")
            
            x = x - self.alpha * grad_Phi
            
            # Check for issues in x
            if np.any(np.isnan(x)) or np.any(np.isinf(x)):
                if logger:
                    logger.error(f"NaN or Inf detected in x at iteration {k}")
                raise ValueError(f"Numerical instability detected: NaN or Inf in x")
            
            # Store the updated y for next warm start
            self.y = y.copy()
            
            # Store history
            history['x'].append(x.copy())
            history['Phi'].append(self.problem.Phi(x))
            history['time'].append(time.time() - start_time)
            
            # Log progress
            if logger and k % 10 == 0:  # Log every 10 iterations
                current_error = np.linalg.norm(x - x_opt)
                logger.info(f"Iteration {k}: error={current_error:.6e}, Phi={self.problem.Phi(x):.6e}")
            
            # Check if target error is reached
            current_error = np.linalg.norm(x - x_opt)
            if current_error <= target_error:
                if logger:
                    logger.info(f"Target error {target_error:.6e} reached at iteration {k}")
                break
        
        if logger:
            logger.info("SingleLoopAlgorithm completed successfully")
        
        return history
    
    def compute_hyper_gradient(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute approximate hyper-gradient using current y"""
        grad_f_x = self.problem.grad_x_f(x, y)
        grad_f_y = self.problem.grad_y_f(x, y)
        
        # Use same implicit function theorem approximation
        grad_y_star = -np.linalg.solve(self.problem.Q_yy, self.problem.Q_xy).T
        
        return grad_f_x + grad_y_star @ grad_f_y


class TrulySingleLoopAlgorithm:
    """Truly single-loop algorithm avoiding explicit Hessian inverse"""
    
    def __init__(self, problem: BilevelProblem, alpha: float = 0.01, beta: float = 0.1, 
                 gamma: float = 0.1, h_max_iter: int = 50):
        self.problem = problem
        self.alpha = alpha  # Outer loop step size
        self.beta = beta    # Inner loop step size
        self.gamma = gamma  # Step size for h computation
        self.h_max_iter = h_max_iter
        self.y = None  # Warm start variable for y
        self.h = None  # Warm start variable for h
    
    def solve_with_accuracy(self, x0: np.ndarray, target_error: float, max_outer_iter: int = 2000,
                         log_file: str = None, y0: np.ndarray = None, h0: np.ndarray = None) -> Dict:
        """Solve until error reaches target or max iterations"""
        x = x0.copy()
        history = {'x': [], 'Phi': [], 'time': []}
        start_time = time.time()
        
        # Set up logging
        logger = None
        if log_file:
            logging.basicConfig(filename=log_file, level=logging.INFO, 
                              format='%(asctime)s - %(levelname)s - %(message)s')
            logger = logging.getLogger(__name__)
            logger.info(f"TrulySingleLoopAlgorithm started with alpha={self.alpha}, beta={self.beta}, gamma={self.gamma}")
        
        # Get optimal solution for error calculation
        x_opt, _ = self.problem.find_optimal_solution()
        
        # Initialize y with provided y0 if available, otherwise use warm start or zeros
        if y0 is not None:
            y = y0.copy()
        elif self.y is not None:
            y = self.y.copy()
        else:
            y = np.zeros(self.problem.dim_y)
        
        # Initialize h with provided h0 if available, otherwise use warm start or zeros
        if h0 is not None:
            self.h = h0.copy()
        elif self.h is None:
            self.h = np.zeros(self.problem.dim_y)
        
        for k in range(max_outer_iter):
            # Compute h_k by solving: min_h 1/2 h^T ∇_yy g h - ∇_y f^T h with warm start
            h = self.compute_h(x, y)
            
            # Check for issues in h
            if np.any(np.isnan(h)) or np.any(np.isinf(h)):
                if logger:
                    logger.error(f"NaN or Inf detected in h at iteration {k}")
                raise ValueError(f"Numerical instability detected: NaN or Inf in h")
            
            # Compute hyper-gradient: ∇_x Φ(x) = ∇_x f - ∇_xy g h
            grad_Phi = self.problem.grad_x_f(x, y) - self.problem.Q_xy.T @ h
            
            # Check for issues in gradient
            if np.any(np.isnan(grad_Phi)) or np.any(np.isinf(grad_Phi)):
                if logger:
                    logger.error(f"NaN or Inf detected in gradient at iteration {k}")
                raise ValueError(f"Numerical instability detected: NaN or Inf in gradient")
            
            # Update x and y simultaneously
            x = x - self.alpha * grad_Phi
            y = y - self.beta * self.problem.grad_y_g(x, y)
            
            # Check for issues in x and y
            if np.any(np.isnan(x)) or np.any(np.isinf(x)):
                if logger:
                    logger.error(f"NaN or Inf detected in x at iteration {k}")
                raise ValueError(f"Numerical instability detected: NaN or Inf in x")
            
            if np.any(np.isnan(y)) or np.any(np.isinf(y)):
                if logger:
                    logger.error(f"NaN or Inf detected in y at iteration {k}")
                raise ValueError(f"Numerical instability detected: NaN or Inf in y")
            
            # Store the updated y and h for next warm start
            self.y = y.copy()
            self.h = h.copy()
            
            # Store history
            history['x'].append(x.copy())
            history['Phi'].append(self.problem.Phi(x))
            history['time'].append(time.time() - start_time)
            
            # Log progress
            if logger and k % 10 == 0:  # Log every 10 iterations
                current_error = np.linalg.norm(x - x_opt)
                logger.info(f"Iteration {k}: error={current_error:.6e}, Phi={self.problem.Phi(x):.6e}")
            
            # Check if target error is reached
            current_error = np.linalg.norm(x - x_opt)
            if current_error <= target_error:
                if logger:
                    logger.info(f"Target error {target_error:.6e} reached at iteration {k}")
                break
        
        if logger:
            logger.info("TrulySingleLoopAlgorithm completed successfully")
        
        return history
    
    def compute_h(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Solve min_h 1/2 h^T ∇_yy g h - ∇_y f^T h using gradient descent"""
        # Initialize h with warm start if available, otherwise use zeros
        if self.h is None:
            self.h = np.zeros(self.problem.dim_y)
        h = self.h.copy()
        
        grad_y_f = self.problem.grad_y_f(x, y)
        hess_yy_g = self.problem.grad_yy_g(x, y)
        
        for _ in range(self.h_max_iter):
            # Gradient of the objective w.r.t. h
            grad = hess_yy_g @ h - grad_y_f
            h = h - self.gamma * grad
        
        return h