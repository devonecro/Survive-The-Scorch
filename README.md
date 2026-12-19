# Survive the Scorch

A Python implementation of **majority voting, k-nearest neighbours (k-NN), and Naive Bayes** classifiers for an artificial-intelligence mini-project set in the world of *The Maze Runner*. The project compares classifiers on numeric and text datasets, produces validation and test metrics, and visualizes k-NN decision maps.

This repository is designed for learning and experimentation. It uses only the Python standard library, includes a worked-example test suite, and provides command-line tools for tuning hyperparameters and explaining predictions.

## Table of Contents

- [Description](#description)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Datasets](#datasets)
- [Visuals](#visuals)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Testing](#testing)
- [Model Evaluation](#model-evaluation)
- [Contributing](#contributing)
- [License](#license)
- [Contact and Acknowledgments](#contact-and-acknowledgments)

## Description

The project implements and evaluates classification algorithms on three datasets:

- **scorch_map**: predicts safe, crank, or storm regions from 2D encounter locations.
- **flare**: predicts survivor states from eight medical measurements.
- **transmissions**: predicts whether a radio message is from WCKD or the Right Arm.

The main workflow trains on the training split, compares settings on the validation split, and evaluates one final chosen model on the test split only once. The implementation makes an important evaluation distinction: test data must not be used to select hyperparameters.

## Features

- Majority-baseline classifier
- k-nearest neighbours with:
  - Euclidean distance
  - Manhattan distance
  - Adjustable `k`
  - Nearest-neighbour tie-breaking
- Min-max feature scaling fitted on training data only
- Bernoulli Naive Bayes for text data
- Add-k smoothing
- Training, validation, and test accuracy reporting
- Confusion matrices
- Misclassification inspection
- k or smoothing parameter sweeps
- k-NN decision-map generation
- Validation-example explanations
- Most-informative Naive Bayes token analysis
- Worked examples for checking implementations

## Tech Stack

- **Language:** Python 3
- **Libraries:** Python standard library only
  - `argparse`
  - `csv`
  - `math`
  - `tkinter` (optional graphical decision maps)
- **Formats:** CSV, plain text, Markdown
- **Visualization:** Matplotlib-generated images and optional Tkinter windows

No NumPy, scikit-learn, pandas, or external Python packages are required.

## Project Structure

```text
Survive-The-Scorch/
├── classify.py       # Main command-line training and evaluation interface
├── classifiers.py    # Majority, k-NN, scaling, and Naive Bayes implementations
├── data.py           # Dataset loading and accuracy/confusion-matrix helpers
├── display.py        # Text and Tkinter decision-map rendering
├── examples.py       # Worked examples that verify classifier behavior
├── util.py           # Logging and numerical helper functions
├── data/             # Training, validation, and test datasets
├── figures/          # Generated model comparison and decision-map images
└── documents/        # Project report in Markdown, PDF, and DOCX formats
```

## Datasets

| Dataset | Type | Features or tokens | Labels |
|---|---|---|---|
| `scorch_map` | Numeric | 2D location (`x`, `y`) | `safe`, `crank`, `storm` |
| `flare` | Numeric | 8 medical measurements | Survivor conditions |
| `transmissions` | Text | Radio-message tokens | `wckd`, `rightarm` |

Each dataset is split into `train`, `validation`, and `test` files inside [data/](/c:/Users/affan/Desktop/Artificial%20Intelligence%20Lab/Project%203/Survive-The-Scorch/data).

List available datasets from the command line:

```powershell
python classify.py --list
```

## Visuals

The following figures summarize k-NN behavior and the resulting region maps.

### k-NN Decision Maps

![k-NN decision maps for k values 1, 5, 25, and 99](figures/maps_2x2.png)

The maps show that small `k` values create complex, overfit boundaries, while very large values oversmooth the map and approach the majority baseline.

### k Sweep

![Training and validation accuracy as k changes](figures/k_sweep.png)

The validation results can be used to select `k` without evaluating the test set.

Additional individual maps are available in [figures/](/c:/Users/affan/Desktop/Artificial%20Intelligence%20Lab/Project%203/Survive-The-Scorch/figures):

- [k = 1](figures/map_k1.png)
- [k = 5](figures/map_k5.png)
- [k = 25](figures/map_k25.png)
- [k = 99](figures/map_k99.png)

The written project report is available in [Markdown](documents/report.md), [PDF](documents/report.pdf), and [DOCX](documents/report.docx).

## Installation

### Prerequisites

- Windows, macOS, or Linux
- Python 3.8 or newer
- A terminal
- Optional: a desktop environment for Tkinter map windows

Check Python:

```powershell
python --version
```

### Clone the Repository

```powershell
git clone https://github.com/devonecro/Survive-The-Scorch.git
cd Survive-The-Scorch
```

### Set Up an Environment

The project has no third-party dependencies, but a virtual environment is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

For Command Prompt instead:

```bat
.venv\Scripts\activate.bat
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
```

No `pip install` dependencies are required.

## Configuration

No environment variables or API keys are required.

Configuration is supplied through command-line arguments:

- `-c, --classifier`: `majority`, `knn`, or `nb`
- `-d, --dataset`: `scorch_map`, `flare`, or `transmissions`
- `-k`: number of neighbours
- `--distance`: `euclidean` or `manhattan`
- `--scale`: fit and apply min-max scaling
- `--smoothing`: Naive Bayes add-k value
- `--map`: display a decision map for `scorch_map`
- `-t, --text`: use a text decision map
- `--test`: evaluate the final model on the test split
- `--sweep`: compare hyperparameter values on the validation split

View every option:

```powershell
python classify.py --help
```

## Usage

### Majority Baseline

```powershell
python classify.py -c majority -d flare
```

### k-NN

Euclidean k-NN on the map:

```powershell
python classify.py -c knn -d scorch_map -k 5
```

Scaled 15-NN with Manhattan distance on the flare dataset:

```powershell
python classify.py -c knn -d flare -k 15 --distance manhattan --scale
```

### k Sweep

Compare several values using training and validation accuracy:

```powershell
python classify.py -c knn -d scorch_map --sweep 1,3,5,9,25
```

### Decision Map

Open a graphical map:

```powershell
python classify.py -c knn -d scorch_map -k 8 --map
```

If a graphical display is unavailable, use a text map:

```powershell
python classify.py -c knn -d scorch_map -k 8 --map --text
```

### Explain a Prediction

Inspect a validation example and its nearest neighbours:

```powershell
python classify.py -c knn -d flare -k 15 --distance manhattan --scale --explain 3
```

Show misclassified examples:

```powershell
python classify.py -c knn -d scorch_map -k 8 --errors 10
```

### Naive Bayes

Train Bernoulli Naive Bayes with smoothing `1`:

```powershell
python classify.py -c nb -d transmissions --smoothing 1
```

Report the ten most distinctive tokens:

```powershell
python classify.py -c nb -d transmissions --top-words 10
```

Compare smoothing values:

```powershell
python classify.py -c nb -d transmissions --sweep 0.01,0.1,1,10
```

### Final Test Evaluation

First select settings using validation sweeps, then evaluate the final choice once:

```powershell
python classify.py -c knn -d scorch_map -k 8 --test
python classify.py -c knn -d flare -k 15 --distance manhattan --scale --test
python classify.py -c nb -d transmissions --smoothing 1 --test
```

Do not repeat the test evaluation across multiple experimental settings; doing so turns the test set into an additional validation set.

## Testing

Run all worked-example checks:

```powershell
python examples.py
```

Run a specific part:

```powershell
python examples.py knn
python examples.py nb
python examples.py scaler
python examples.py distances
```

The `examples.py` script checks implementation behavior against values worked out by hand. Passing these checks validates core operations but should be combined with the dataset-level accuracy tests.

## Model Evaluation

The project uses three dataset splits:

- **Training:** fit the model and learn class/data statistics.
- **Validation:** compare hyperparameters and select the final design.
- **Test:** estimate performance once after all settings are fixed.

Accuracy is reported as a percentage, with training and validation counts, a confusion matrix, and elapsed timing. k-NN test-map generation also verifies that feature scaling is fit only on training data.

## Contributing

Contributions are welcome. For focused improvements:

1. Fork the repository and create a descriptive branch.
2. Keep changes limited to one bug fix or feature.
3. Follow the existing data and classifier interfaces:
   - `train(data, labels)`
   - `classify(datum)`
   - `classifyAll(data)`
4. Run the worked examples:

   ```powershell
   python examples.py
   ```

5. Exercise relevant command-line combinations.
6. Open a pull request that explains the change and includes test evidence.

To report a bug or request a feature, open a GitHub issue with:

- Steps to reproduce
- Expected and actual behavior
- Python version
- Operating system
- Complete command or code example
- Relevant logs or output

Please do not commit generated virtual environments or local editor settings.

## License

No license file is currently included in this repository. Copyright for the source and documentation remains with the respective authors unless the repository owner publishes a separate license.

Before reusing or redistributing this project, obtain permission from the repository owner or check with the maintainers.

## Contact and Acknowledgments

- **Project repository:** [devonecro/Survive-The-Scorch](https://github.com/devonecro/Survive-The-Scorch)
- **Repository owner:** [devonecro](https://github.com/devonecro)
- **Contributors documented in the report:**
  - Tayyab Ahmed Minhas (BSCS25031)
  - Affan Saleem (BSCS25019)

Acknowledgments:

- The project report and evaluation figures were prepared for the Artificial Intelligence mini-project.
- The implementation is based on standard majority-vote, k-NN, feature-scaling, and Bernoulli Naive Bayes concepts.
- Datasets and project exercise structure are provided by the course materials associated with this repository.