# Perioperative Risk Prediction using Mixture of Experts (MoE)

## Project Overview

This project implements a perioperative risk prediction system based on the Mixture of Experts (MoE) model to predict postoperative adverse outcomes, including 30-day mortality, acute kidney injury (AKI), acute liver injury (ALI), pulmonary complications, and cardiac complications.

## Key Features

- **Mixture of Experts Architecture**: Uses multiple temporal expert models (LSTM/GRU/BiLSTM/BiGRU) to process intraoperative dynamic data.
- **Dynamic Routing Mechanism**: Adapts and weights expert models based on static features.
- **Multimodal Data Fusion**: Integrates preoperative laboratory tests, intraoperative vital signs, and static features.
- **Multi-task Prediction**: Supports prediction of various perioperative adverse outcomes.
- **Cross-center Validation**: Validated on both INSPIRE and West China Hospital datasets.

## Project Structure

```
github/
├── modeling/                          # Model definitions and utilities
│   ├── model1.py                      # MoE and expert model definitions
│   ├── dataloader.py                  # Data loader
│   ├── utils.py                       # Training utilities and logger
│   ├── utils_plot.py                  # Visualization tools
│   └── helper.R                       # Auxiliary R functions
├── param_folder_huaxi/                # Standardization parameters for Huaxi dataset
│   ├── z_param_lab.csv                # Lab test parameters
│   ├── z_param_vit.csv                # Vital sign parameters
│   └── z_param_x_s.csv                # Static feature parameters
├── param_folder_inspire/              # Standardization parameters for INSPIRE dataset
│   ├── z_param_lab.csv
│   ├── z_param_vit.csv
│   └── z_param_x_s.csv
├── data_extract_huaxi.R               # Data extraction/preprocessing for Huaxi dataset
├── data_extract_inspire.R             # Data extraction/preprocessing for INSPIRE dataset
├── EMR_LIP.R                          # Core EHR data processing library
└── postoperative_tasks_modeling.py    # Main training script
```

## Model Architecture

### MoE Prediction Model (MoEPredModel)

The model consists of the following key components:

1. **Router Network**: Computes expert weights based on static features.
2. **Static Feature Extractor**: Extracts representations from preoperative static features.
3. **Expert Models**: K parallel temporal models process intraoperative dynamic data.
   - Supported expert types: LSTM, BiLSTM, BiLSTM+Attention, GRU, BiGRU, BiGRU+Attention
4. **Prediction Layer**: Fuses expert outputs and static features for final predictions.

### Input Data

- **Static Features** (115 dimensions): 
  - Demographics (age, sex, BMI, etc.)
  - Preoperative comorbidities
  - Preoperative laboratory tests + missing value masks

- **Dynamic Features** (143 dimensions per timestep):
  - Intraoperative vital signs (heart rate, blood pressure, oxygen saturation, etc.)
  - Missing data masks

### Output

- Prediction tasks: 30-day mortality, ICU admission, acute kidney injury, acute liver injury, pulmonary complications, cardiac complications

## Environment Setup

### Python Dependencies

```bash
torch>=1.10.0
numpy>=1.20.0
pandas>=1.3.0
scikit-learn>=0.24.0
tqdm
scipy
matplotlib
```

### R Dependencies

```r
data.table
dplyr
magrittr
mice
parallel
lubridate
RPostgreSQL
stringr
readxl
```

### Installation

```bash
# Create a virtual environment
conda create -n moe_pred python=3.8
conda activate moe_pred

# Install Python dependencies
pip install torch numpy pandas scikit-learn tqdm scipy matplotlib

# Install R packages
R
install.packages(c("data.table", "dplyr", "magrittr", "mice", 
                   "parallel", "lubridate", "RPostgreSQL", 
                   "stringr", "readxl"))
```

## Usage

### 1. Data Preprocessing

#### INSPIRE Dataset

```bash
Rscript data_extract_inspire.R
```

This script will:
- Extract relevant features from raw INSPIRE data
- Process preoperative laboratory results (most recent within 7 days)
- Resample intraoperative vital signs (5-minute intervals)
- Handle missing and extreme values
- Generate standardization parameters
- Split data into training (70%), test (20%), and validation (10%) sets

#### Huaxi Dataset

```bash
Rscript data_extract_huaxi.R
```

The preprocessing flow is the same as the INSPIRE dataset.

### 2. Model Training

Edit configuration parameters in `postoperative_tasks_modeling.py`:

```python
# Task configuration
task_name = 'death_30d'  # Options: death_30d, have_aki, have_ali, etc.
y_index = 0

# Model configuration
static_input_size = 115      # Static feature dimension
dynamic_input_size = 143     # Dynamic feature dimension
num_experts = 4              # Number of experts
expert_hidden_size = 128     # Expert model hidden size
static_hidden_size = 64      # Static feature extractor hidden size
router_hidden_size = 32      # Router hidden size
expert_model = "lstm"        # Type of expert model

# Training parameters
EPOCHS = 100
lr = 0.001
weight_decay = 0.001
batch_size = 150
```

To start training:

```bash
python postoperative_tasks_modeling.py
```

### 3. Model Evaluation and Prediction

After training, the best model will be saved in the `checkpoints/` directory:
- `{task_name}_postop_pred_moe_{dataset}_best.pth`: Best model
- `{task_name}_postop_pred_moe_{dataset}_latest.pth`: Latest model
- `training_log.txt`: Training log

To load the model and make predictions:

```python
from modeling.model1 import MoEPredModel
from modeling.utils import Logger
import torch

# Initialize logger and model
logger = Logger(save_dir='checkpoints', model_name=task_name + "_postop_pred_moe_huaxi")
model = MoEPredModel(...)
model = logger.load_best_model(model)
model.eval()

# Make prediction
with torch.no_grad():
    predictions = model([x_static, x_dynamic_list])
```

## Data Format

### Processed Data Structure

Each surgical case is stored in a separate folder and includes the following CSV files:

- `lab.csv`: Preoperative laboratory tests (filled)
- `mask_lab.csv`: Missing mask for laboratory tests
- `vit.csv`: Intraoperative vital signs (resampled)
- `mask_vit.csv`: Missing mask for vital signs
- `x_s.csv`: Static features (after one-hot encoding)
- `y_static.csv`: Prediction targets
- `y_mask1.csv`: Mask for target variables
- `lab_raw.csv`: Raw laboratory data
- `vit_raw.csv`: Raw vital sign data

### Variable Dictionary

Variable definitions are stored in `var_dict.xlsx` with three worksheets:
1. **lab**: Laboratory test variables
2. **vit**: Vital sign variables
3. **static**: Static feature variables

Each variable includes the following attributes:
- `itemid`: Variable name
- `value_type`: Data type (num/bin/cat/ord)
- `low/high`: Numerical range
- `valid_value`: Valid categorical values
- `fill1/fill2`: Imputation methods
- `agg_f`: Aggregation function

## Core Modules

### EMR_LIP.R

Core EHR data processing library, providing functions:
- `resample_long()`: Temporal data resampling
- `get_mask()`: Generate missing data masks
- `fill()`: Missing value imputation
- `to_onehot()`: One-hot encoding for categorical variables
- `remove_extreme_value_long()`: Outlier removal
- `get_stat_long()/get_stat_wide()`: Calculate standardization parameters

### modeling/model1.py

Defines all model architectures:
- `MLP`: Multilayer Perceptron
- `LSTM/BiLSTM/BiLSTMWithAttention`: LSTM variants
- `GRU/BiGRU/BiGRUWithAttention`: GRU variants
- `MoEPredModel`: Mixture of Experts prediction model

### modeling/dataloader.py

The `INSPIRE` class implements data loading features:
- Supports batch loading and iteration
- Automated data standardization
- Handles variable-length sequences

### modeling/utils.py

Training utilities:
- `Logger`: Handles training log and model checkpoint management
- `calculate_integrated_gradients()`: Feature importance analysis (Integrated Gradients method)

## Experimental Results

The model is evaluated on two datasets:

- **INSPIRE Dataset**: A public perioperative medical research dataset
- **Huaxi Dataset**: Real-world data from West China Hospital, Sichuan University

Supported prediction tasks:
- 30-day in-hospital mortality
- ICU admission requirement
- Acute kidney injury (AKI)
- Acute liver injury (ALI)
- Postoperative pulmonary complications
- Postoperative cardiac complications

## Performance Optimization

- GPU-accelerated training (automatically detects CUDA)
- Efficient batching for variable-length sequences
- Early stopping to prevent overfitting
- Automatic model checkpointing

## Citation

If you use the code or methods from this project, please cite:

```bibtex
@article{MOE_perioperative,
  title={Mixture of Experts Model for Perioperative Risk Prediction},
  author={Your Name},
  year={2024}
}
```

## License

[Please add license information as required]

## Contact

For questions or suggestions, please contact:
- Email: [your.email@example.com]
- GitHub Issues: [Project Issue Page]

## Acknowledgments

- The INSPIRE data group
- West China Hospital, Sichuan University

---

**Note**: This project is for research purposes only and should not be used directly for clinical decision-making. Any clinical application requires rigorous validation and regulatory approval.
