# Glucose-Insulin PDE Model: Forward Simulation & Inverse Estimation

## Overview

This project implements a glucose-insulin regulation model using Partial Differential Equations (PDE) to simulate blood glucose dynamics in Type 1 Diabetes (T1DM) patients. The model solves the inverse problem to estimate physiological parameters from CGM (Continuous Glucose Monitoring) data.

## Project Structure

### Main Entry Points

The project consists of several Python scripts that serve different purposes:

- **`forward_simulation.py`**: Main script for running forward PDE simulations with known parameters
- **`inverse_estimation.py`**: Main script for parameter estimation from CGM data (single optimization run)
- **`inverse_estimation_training.py`**: Main script for training with validation split and multi-horizon evaluation
- **`evaluation_metrics.py`**: Utility module for calculating performance metrics
- **`usda_lookup.py`**: Standalone tool for looking up glucose content in foods
- **`test_parameters.py`**: Script for testing parameter sets and quick evaluations

### Core Modules

#### 1. `forward_simulation.py` - Forward Simulation (Hàm Thuận)
- **Purpose**: Simulates glucose-insulin dynamics using PDE system
- **Key Components**:
  - `glucose_insulin_pde()`: PDE system describing glucose-insulin interaction
  - `ModelParams`: Parameter class containing physiological constants
  - `run_simulation()`: Executes forward simulation with given parameters
- **Features**:
  - Neumann boundary conditions (zero flux)
  - Time-varying glucose input from meals
  - Spatial discretization using finite differences
  - RK45 integration for time evolution

#### 2. `inverse_estimation.py` - Inverse Problem (Hàm Nghịch)
- **Purpose**: Estimates model parameters from experimental CGM data
- **Key Components**:
  - `simulate_model()`: Wrapper for parameter estimation
  - `loss_L2_TV()`: L2 loss with Total Variation regularization
  - `estimate_parameters()`: Optimization routine using Nelder-Mead
- **Features**:
  - Multiple loss functions (L1, L2, Huber)
  - Parameter bounds enforcement
  - NaN handling for failed simulations
  - Physiological constraints

#### 3. `inverse_estimation_training.py` - Training with Validation (Hàm Train)
- **Purpose**: Train and validate model with proper train/validation split
- **Key Components**:
  - `split_train_validation()`: Time-based data splitting (80/20)
  - `evaluate_forecast_horizons()`: Multi-horizon forecast evaluation (30min, 60min, 90min)
  - Training and validation phases
- **Features**:
  - Chronological train/validation split (not random)
  - Multi-horizon evaluation following international standards
  - Comprehensive evaluation metrics
  - Parameter saving and result visualization

#### 4. `usda_lookup.py` - Glucose Database Tool (Tool Search Glucose)
- **Purpose**: Lookup tool for glucose content in foods
- **Features**:
  - USDA database integration
  - Food search functionality
  - Nutritional information retrieval

#### 5. `evaluation_metrics.py` - Performance Metrics
- **Purpose**: Calculate comprehensive evaluation metrics for model performance
- **Metrics**:
  - **MAE**: Mean Absolute Error
  - **MSE**: Mean Squared Error
  - **RMSE**: Root Mean Square Error
  - **MAPE**: Mean Absolute Percentage Error
  - **R²**: Coefficient of Determination
  - **Correlation**: Pearson Correlation Coefficient
  - **Max Error**: Maximum Absolute Error
  - **Median AE**: Median Absolute Error
  - **Summary Statistics**: Mean and standard deviation of true/predicted values

## Model Description

### PDE System
The model describes glucose-insulin dynamics using a 1D PDE system:

```
∂G/∂t = DG ∂²G/∂x² - vG ∂G/∂x + G_in - c I G - μG G
∂I/∂t = DI ∂²I/∂x² - vI ∂I/∂x + a Gⁿ/(m + G)ⁿ - μI I
```

Where:
- G: Glucose concentration (mg/dL)
- I: Insulin concentration
- x: Spatial coordinate along blood vessel
- t: Time

### Parameters
- `d_G, d_I`: Diffusion coefficients
- `v_G, v_I`: Advection velocities
- `c`: Glucose-insulin interaction strength
- `a`: Insulin production rate
- `n`: Hill coefficient for insulin secretion
- `m`: Glucose concentration for half-maximal insulin secretion
- `μ_G, μ_I`: Decay rates
- `G_in`: External glucose input (meals)

## Installation & Setup

```bash
# Clone repository
git clone [repository_url]
cd glucose-insulin-pde-model

# Install dependencies
pip install numpy pandas scipy matplotlib openpyxl requests

# For USDA lookup functionality, get API key from:
# https://fdc.nal.usda.gov/api-key-signup.html
```

## Usage

### Quick Start

```bash
# Run forward simulation
python forward_simulation.py

# Run inverse estimation
python inverse_estimation.py

# Run training with validation
python inverse_estimation_training.py

# Search food glucose content
python usda_lookup.py
```

### Forward Simulation
```python
from forward_simulation import ModelParams, run_simulation
import matplotlib.pyplot as plt

# Set parameters
params = ModelParams()
params.a = 6.27  # Insulin production rate

# Run simulation
sol = run_simulation(params)

# Plot results
plt.plot(sol.t, sol.y[25, :])  # Glucose at center
plt.show()
```

### Inverse Estimation
```python
from inverse_estimation import estimate_parameters, loss_L2_TV

# Initial parameters
x0 = [0.0013, 0.00018, 0.05, 0.05, 0.0005, 6.27, 2, 150, 0.015, 0.2]

# Estimate parameters
theta = estimate_parameters(
    lambda x: loss_L2_TV(x, lam=0.1),
    x0=x0,
    method='Nelder-Mead'
)
```

### Training with Validation
```python
from inverse_estimation_training import split_train_validation

# Split data (80% train, 20% validation)
t_train, G_train, G_input_train, t_val, G_val, G_input_val = split_train_validation(
    t_data, G_data, G_input, train_ratio=0.8
)

# Run training and evaluation
# (See inverse_estimation_training.py for complete workflow)
```

## Data

### Shanghai T1DM Dataset
- Patient: 1001_0_20210730.xlsx
- Features: CGM readings, glucose input from meals
- Time resolution: ~5-15 minutes
- Duration: Multiple days

### Data Preprocessing
- Remove missing CGM values
- Interpolate to uniform time grid
- Expand meal glucose input over absorption time
- Normalize timestamps

## Evaluation

### Standard Metrics
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **MSE**: Mean Squared Error
- **MAPE**: Mean Absolute Percentage Error
- **R²**: Coefficient of Determination
- **Correlation**: Pearson Correlation Coefficient
- **Max Error**: Maximum Absolute Error
- **Median AE**: Median Absolute Error

### Multi-Horizon Forecast
Following international standards for glucose prediction:
- **30-minute horizon**: Short-term prediction
- **60-minute horizon**: Medium-term prediction
- **90-minute horizon**: Extended prediction

## Results

### Output Files
- `results/training_validation_YYYY-MM-DD_patient.png`: Training/validation plots
- `results/trained_params_patient.txt`: Estimated parameters
- `results/inverse_fit_L2_TV_YYYY-MM-DD_patient.png`: Final fit plots

### Performance Expectations
- Training RMSE: < 20 mg/dL
- Validation RMSE: < 25 mg/dL
- 30min forecast: < 15 mg/dL MAE
- 60min forecast: < 20 mg/dL MAE
- 90min forecast: < 25 mg/dL MAE

## Known Issues and Limitations

### Vấn đề Hội tụ Ước tính Tham số
**Lưu ý quan trọng**: Khi chạy Ước tính ngược (`inverse_estimation.py` hoặc `inverse_estimation_training.py`), thuật toán tối ưu hóa thường hội tụ đến các giá trị tham số tạo ra mô phỏng trong một miền giá trị. Các tham số hội tụ này thường tạo ra các dự đoán nồng độ glucose cách xa đáng kể so với các phép đo CGM thực tế quan sát được, mặc dù đạt được sự hội tụ toán học.

**Triệu chứng**:
- Thuật toán tối ưu hội tụ thành công (giá trị mất mát thấp)
- Giá trị glucose mô phỏng ở trong phạm vi không thực tế (thường quá cao hoặc quá thấp)
- Kiểm tra trực quan cho thấy khớp kém giữa đường cong glucose mô phỏng và thực tế
- MAE rất cao khi chạy cross validation, thường hơn 100

**Nguyên nhân tiềm ẩn**:
- Hệ PDE có thể có vấn đề


## Dependencies

```bash
pip install numpy pandas scipy matplotlib openpyxl requests
```

**Note**: For `usda_lookup.py`, you'll need to obtain a free API key from [USDA FoodData Central](https://fdc.nal.usda.gov/api-key-signup.html).

## Mathematical Background

### Hill Function
Insulin secretion follows Hill kinetics:
```
Insulin production = a * (Gⁿ) / (mⁿ + Gⁿ)
```

### Total Variation Regularization
Parameter smoothness regularization:
```
TV(θ) = Σ|θ_{i+1} - θ_i|
```

### Optimization
- **Method**: Nelder-Mead simplex algorithm
- **Bounds**: Physiologically plausible parameter ranges
- **Convergence**: maxiter=500, relative tolerance=1e-4

## Future Work

1. **Model Extensions**:
   - 2D spatial domain
   - Multi-compartment model
   - Exercise and stress effects

2. **Advanced Methods**:
   - Bayesian parameter estimation
   - Deep learning integration
   - Real-time parameter adaptation

3. **Clinical Applications**:
   - Personalized treatment optimization
   - Automated insulin dosing
   - Predictive hypoglycemia alerts

## Citation

If you use this code in your research, please cite:

```bibtex
@article{tran2024glucose,
  title={Glucose-Insulin PDE Model: Forward Simulation and Inverse Estimation for Type 1 Diabetes},
  author={Tran, Hieu},
  journal={PhD Thesis - Solving Inverse Problems through ODE-Formulated Diffusion Dynamics},
  year={2024}
}
```

## Acknowledgments

- **Supervisor**: [Supervisor Name]
- **Dataset**: Shanghai T1DM Dataset (with permission)
- **Funding**: [Funding source if applicable]

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## References

1. [Relevant papers on glucose-insulin modeling]
2. [Shanghai T1DM dataset paper]
3. [International standards for glucose prediction evaluation]
4. [USDA FoodData Central API Documentation](https://fdc.nal.usda.gov/)
