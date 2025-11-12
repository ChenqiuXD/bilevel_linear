#  Overall description
This is a repository to test the linear convergence of single-loop algorithm and fully single-loop algorithm in bilevel optimization problems. Three algorithms: double-loop, single-loop, fully single-loop (avoids Hessian inverse) are implemented. 

# Running
You can directly run the `test.py` file to see the result. We repeat the algorithms for ten times and compute the average plots. Detailed convergence log is saved to `output.log` file for LLM agent to read them.

# Results
![Convergence Results](result_5D_accuracy.png)

## Subfigure Descriptions
1. **Distance to Optimal Solution vs Iteration (Mean ± Std)**: Shows the convergence of algorithms over iterations with mean values and standard deviation as shaded regions
2. **Distance to Optimal Solution vs Time (Mean ± Std)**: Displays the convergence over computational time with mean values and standard deviation
3. **Mean Curves with Linear Fit (Iterations)**: Presents the mean convergence curves with linear regression fits to analyze linear convergence rates
4. **Mean Curves with Sublinear Fit (Iterations)**: Shows the mean convergence curves with sublinear regression fits to analyze sublinear convergence patterns 

# Conclusion
The experiment shows that both algorithms converge linearly, not sub-linearly.