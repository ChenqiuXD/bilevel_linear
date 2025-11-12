#!/usr/bin/env python3
"""
Test the bilevel optimization algorithms with 800 dimensions
"""

from bilevel_optimization import BilevelProblem, DoubleLoopAlgorithm, SingleLoopAlgorithm, TrulySingleLoopAlgorithm
import numpy as np
import matplotlib.pyplot as plt


def main():    
    # Select algorithms to run (modify this list to choose which algorithms to test)
    algorithms_to_run = ["Single-loop", "Truly single-loop"]
    
    # Number of runs with different initial variables
    num_runs = 10
    
    # Set target error to 0.1 as requested, but use smaller dimensions for stability
    target_error = 1e-6
    max_outer_iter = 10000
    print(f"\nTarget error set to: {target_error:.6e}")
    print(f"Number of runs: {num_runs}")
    
    # Create smaller problem for numerical stability
    dim_x, dim_y = 5, 500
    problem = BilevelProblem(dim_x=dim_x, dim_y=dim_y)
    x_opt, y_opt = problem.find_optimal_solution()
    
    print(f"Optimal solution found:")
    print(f"Φ(x_opt) = {problem.Phi(x_opt):.6f}")
    
    # Define tunable parameters for each algorithm
    algorithm_params = {
        'Double-loop': {
            'alpha': 1e-6,       # Outer loop step size (increased from 0.001)
            'beta': 1e-2,        # Inner loop step size
            'epsilon': 1e-3,    # Inner convergence tolerance
            'max_inner_iter': 1000
        },
        'Single-loop': {
            'alpha': 1e-4,      # Outer loop step size
            'beta': 1e-2         # Inner loop step size
        },
        'Truly single-loop': {
            'alpha': 1e-4,      # Outer loop step size
            'beta': 1e-2,        # Inner loop step size
            'gamma': 1e-2,       # Step size for h computation
            'h_max_iter': 50
        }
    }
    
    # Step 2: Run selected algorithms with accuracy-based stopping
    print(f"\nStep 2: Running selected algorithms until error ≤ {target_error:.6e} or max iterations reached...")
    print(f"Algorithms to run: {algorithms_to_run}")
    
    algorithms = {}
    for name in algorithms_to_run:
        if name in algorithm_params:
            if name == 'Double-loop':
                algorithms[name] = DoubleLoopAlgorithm(problem, **algorithm_params[name])
            elif name == 'Single-loop':
                algorithms[name] = SingleLoopAlgorithm(problem, **algorithm_params[name])
            elif name == 'Truly single-loop':
                algorithms[name] = TrulySingleLoopAlgorithm(problem, **algorithm_params[name])
    
    # Store results for each run
    all_results = {}
    
    # Run each algorithm multiple times with different initial variables
    for run_idx in range(num_runs):
        print(f"\n=== Run {run_idx + 1}/{num_runs} ===")
        
        # Generate different initial variables for this run
        x0 = np.random.randn(dim_x)  # Random initialization for x
        y0 = np.random.randn(dim_y)  # Random initialization for y
        h0 = np.random.randn(dim_y)  # Random initialization for h (for Truly single-loop)
        
        print(f"Initial x0 norm: {np.linalg.norm(x0):.4f}")
        print(f"Initial y0 norm: {np.linalg.norm(y0):.4f}")
        print(f"Initial h0 norm: {np.linalg.norm(h0):.4f}")
        
        run_results = {}
        
        for name, algorithm in algorithms.items():
            print(f"\nRunning {name} algorithm with accuracy stopping...")
            print(f"Parameters: {algorithm_params[name]}")

            # Use the solve_with_accuracy method with logging only
            if name == "Truly single-loop":
                # For Truly single-loop, we need to pass h0 as well
                history = algorithm.solve_with_accuracy(
                    x0, target_error, max_outer_iter=max_outer_iter, 
                    log_file='output.log', y0=y0, h0=h0
                )
            else:
                # For other algorithms, just pass x0
                history = algorithm.solve_with_accuracy(
                    x0, target_error, max_outer_iter=max_outer_iter, 
                    log_file='output.log', y0=y0
                )
            run_results[name] = history
            
            final_error = np.linalg.norm(history['x'][-1] - x_opt)
            total_time = history['time'][-1]
            iterations = len(history['x'])
            
            print(f"  Iterations: {iterations}")
            print(f"  Final error: {final_error:.6e}")
            print(f"  Total time: {total_time:.4f} seconds")
            print(f"  Final Φ(x): {history['Phi'][-1]:.6f}")
            print(f"  Target reached: {final_error <= target_error}")
        
        # Store results for this run
        all_results[run_idx] = run_results
    
    # Calculate mean and standard deviation across runs
    print("\n=== Calculating mean and standard deviation across runs ===")
    
    # Find the maximum number of iterations across all runs for consistent alignment
    max_iterations = 0
    for run_idx in range(num_runs):
        for name in algorithms_to_run:
            if name in all_results[run_idx]:
                max_iterations = max(max_iterations, len(all_results[run_idx][name]['x']))
    
    print(f"Maximum iterations across all runs: {max_iterations}")
    
    # Prepare data structures for mean and std calculation
    results = {}
    for name in algorithms_to_run:
        results[name] = {
            'x': [],
            'Phi': [],
            'time': [],
            'errors': []
        }
    
    # Collect all data, padding shorter runs with their last values
    for run_idx in range(num_runs):
        for name in algorithms_to_run:
            if name in all_results[run_idx]:
                history = all_results[run_idx][name]
                
                # Calculate errors for this run
                errors = np.array([np.linalg.norm(x - x_opt) for x in history['x']])
                
                # Pad arrays if necessary
                current_length = len(history['x'])
                if current_length < max_iterations:
                    # Pad with the last value
                    padded_x = np.vstack([history['x']] + [history['x'][-1].reshape(1, -1)] * (max_iterations - current_length))
                    padded_Phi = np.concatenate([history['Phi'], [history['Phi'][-1]] * (max_iterations - current_length)])
                    padded_time = np.concatenate([history['time'], [history['time'][-1]] * (max_iterations - current_length)])
                    padded_errors = np.concatenate([errors, [errors[-1]] * (max_iterations - current_length)])
                else:
                    padded_x = history['x']
                    padded_Phi = history['Phi']
                    padded_time = history['time']
                    padded_errors = errors
                
                results[name]['x'].append(padded_x)
                results[name]['Phi'].append(padded_Phi)
                results[name]['time'].append(padded_time)
                results[name]['errors'].append(padded_errors)
    
    # Calculate mean and standard deviation
    for name in algorithms_to_run:
        # Convert to numpy arrays for easier calculation
        results[name]['x'] = np.array(results[name]['x'])
        results[name]['Phi'] = np.array(results[name]['Phi'])
        results[name]['time'] = np.array(results[name]['time'])
        results[name]['errors'] = np.array(results[name]['errors'])
        
        # Calculate mean and std
        results[name]['x_mean'] = np.mean(results[name]['x'], axis=0)
        results[name]['Phi_mean'] = np.mean(results[name]['Phi'], axis=0)
        results[name]['time_mean'] = np.mean(results[name]['time'], axis=0)
        results[name]['errors_mean'] = np.mean(results[name]['errors'], axis=0)
        
        results[name]['x_std'] = np.std(results[name]['x'], axis=0)
        results[name]['Phi_std'] = np.std(results[name]['Phi'], axis=0)
        results[name]['time_std'] = np.std(results[name]['time'], axis=0)
        results[name]['errors_std'] = np.std(results[name]['errors'], axis=0)
        
        # Calculate mean error for the mean trajectory
        results[name]['mean_trajectory_errors'] = np.array([np.linalg.norm(x - x_opt) for x in results[name]['x_mean']])
        
        print(f"{name}: Mean final error = {results[name]['errors_mean'][-1]:.6e} ± {results[name]['errors_std'][-1]:.6e}")
    
    # Create custom plot with mean and std deviation
    # 1x4 layout: Original curves with mean and std, and mean curves with fits
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    
    # Define consistent colors for algorithms
    algorithm_colors = {
        'Single-loop': 'red',
        'Truly single-loop': 'blue',
        'Double-loop': 'green'
    }
    
    # Plot 1: ||x_k - x*|| vs iterations (Distance to optimum - Iteration) with mean and std
    ax1 = axes[0]
    for name in algorithms_to_run:
        if name in results:
            color = algorithm_colors.get(name, 'black')
            iterations = np.array(range(len(results[name]['errors_mean'])))
            
            # Plot mean curve
            ax1.semilogy(iterations, results[name]['errors_mean'], label=name, color=color, linewidth=2)
            
            # Plot standard deviation as shaded area
            std_upper = results[name]['errors_mean'] + results[name]['errors_std']
            std_lower = np.maximum(results[name]['errors_mean'] - results[name]['errors_std'], 1e-10)  # Avoid log(0)
            ax1.fill_between(iterations, std_lower, std_upper, alpha=0.2, color=color)
    
    ax1.axhline(y=target_error, color='r', linestyle='--', label='Target Error')
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('||x_k - x*||')
    ax1.set_title('Distance to Optimal Solution vs Iteration (Mean ± Std)')
    ax1.legend()
    ax1.grid(True)
    
    # Plot 2: ||x_k - x*|| vs time (Distance to optimum - Time) with mean and std
    ax2 = axes[1]
    for name in algorithms_to_run:
        if name in results:
            color = algorithm_colors.get(name, 'black')
            
            # Plot mean curve
            ax2.semilogy(results[name]['time_mean'], results[name]['errors_mean'], label=name, color=color, linewidth=2)
            
            # Plot standard deviation as shaded area
            std_upper = results[name]['errors_mean'] + results[name]['errors_std']
            std_lower = np.maximum(results[name]['errors_mean'] - results[name]['errors_std'], 1e-10)  # Avoid log(0)
            ax2.fill_between(results[name]['time_mean'], std_lower, std_upper, alpha=0.2, color=color)
    
    ax2.axhline(y=target_error, color='r', linestyle='--', label='Target Error')
    ax2.set_xlabel('Time (seconds)')
    ax2.set_ylabel('||x_k - x*||')
    ax2.set_title('Distance to Optimal Solution vs Time (Mean ± Std)')
    ax2.legend()
    ax2.grid(True)
    
    # Plot 3: Mean curves with linear fit (iterations)
    ax3 = axes[2]
    for name in algorithms_to_run:
        if name in results:
            color = algorithm_colors.get(name, 'black')
            iterations = np.array(range(len(results[name]['errors_mean'])))
            
            # Plot mean curve
            ax3.semilogy(iterations, results[name]['errors_mean'], label=f'{name} mean', color=color, linewidth=2)
            
            # Add linear fit for mean curve
            if len(results[name]['errors_mean']) > 10:
                # Skip first few points for stability
                iterations_subset = iterations[5:]
                errors_subset = results[name]['errors_mean'][5:]
                
                if len(iterations_subset) > 1 and np.all(np.isfinite(errors_subset)) and np.all(errors_subset > 0):
                    # Linear fit: log10(error) = a * iteration + b
                    log_errors = np.log10(errors_subset)
                    coeffs = np.polyfit(iterations_subset, log_errors, 1)
                    trend_line = 10**(coeffs[0] * iterations_subset + coeffs[1])
                    ax3.semilogy(iterations_subset, trend_line, '--', alpha=0.7, color=color,
                               label=f'{name} linear (slope={coeffs[0]:.4f})')
    
    ax3.axhline(y=target_error, color='r', linestyle='--', label='Target Error')
    ax3.set_xlabel('Iteration')
    ax3.set_ylabel('||x_k - x*||')
    ax3.set_title('Mean Curves with Linear Fit (Iterations)')
    ax3.legend()
    ax3.grid(True)
    
    # Plot 4: Mean curves with sublinear fit (iterations)
    ax4 = axes[3]
    for name in algorithms_to_run:
        if name in results:
            color = algorithm_colors.get(name, 'black')
            iterations = np.array(range(len(results[name]['errors_mean'])))
            
            # Plot mean curve
            ax4.semilogy(iterations, results[name]['errors_mean'], label=f'{name} mean', color=color, linewidth=2)
            
            # Add sublinear fit for mean curve
            if len(results[name]['errors_mean']) > 10:
                # Skip first few points for stability
                iterations_subset = iterations[5:]
                errors_subset = results[name]['errors_mean'][5:]
                
                if len(iterations_subset) > 1 and np.all(np.isfinite(errors_subset)) and np.all(errors_subset > 0):
                    # Sublinear fit: error = x * iteration^(-y)
                    # Taking log: log(error) = log(x) - y * log(iteration)
                    log_iterations_subset = np.log10(iterations_subset[iterations_subset > 0])
                    log_errors_subset = np.log10(errors_subset[iterations_subset > 0])
                    
                    if len(log_iterations_subset) > 1 and np.all(np.isfinite(log_errors_subset)):
                        # Linear regression on log-log scale
                        sublinear_coeffs = np.polyfit(log_iterations_subset, log_errors_subset, 1)
                        # sublinear_coeffs[0] = -y (slope), sublinear_coeffs[1] = log10(x) (intercept)
                        y_param = -sublinear_coeffs[0]
                        x_param = 10**sublinear_coeffs[1]
                        
                        # Generate sublinear trend line
                        sublinear_trend = x_param * (iterations_subset ** (-y_param))
                        ax4.semilogy(iterations_subset, sublinear_trend, ':', alpha=0.7, color=color,
                                   label=f'{name} sublinear (x={x_param:.2e}, y={y_param:.3f})')
    
    ax4.axhline(y=target_error, color='r', linestyle='--', label='Target Error')
    ax4.set_xlabel('Iteration')
    ax4.set_ylabel('||x_k - x*||')
    ax4.set_title('Mean Curves with Sublinear Fit (Iterations)')
    ax4.legend()
    ax4.grid(True)
    
    plt.tight_layout()
    plt.savefig('result_5D_accuracy.png', dpi=300, bbox_inches='tight')
    print(f"\nResults saved to result_5D_accuracy.png")
    plt.show()


if __name__ == "__main__":
    main()