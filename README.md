# FairSurvOOD

FairSurvOOD evaluates survival models under in-distribution (ID) and
out-of-distribution (OOD) shifts. It reports utility and fairness metrics for
DeepSurv, DeepHit, and NnetSurv models with plain, and fairness strategies 
(e.g., oversampling, protected-attribute removal).

## Installation

Create and activate a Conda environment, then install the required packages:

```bash
conda create -n fairsurvood python=3.10
conda activate fairsurvood

python -m pip install torch pycox torchtuples pandas numpy scikit-learn scikit-learn-pandas
```

Clone the repository and run the commands below from its root directory:

```bash
git clone https://github.com/bonomi-research/FairSurvOOD.git
cd FairSurvOOD
```

## Usage

Run the evaluation script from the repository root:

```bash
python src/ModelEvals.py \
  --data_name flchain \
  --data_path data/flchain.csv \
  --split_attribute sample.yr \
  --protected_attribute sex \
  --result_path res/flchain_surv_results.csv \
  --max_runs 10
```

The example evaluates the FLChain dataset for 10 runs and writes a CSV
containing model, utility, and fairness results to
`res/flchain_surv_results.csv`. The example in this README uses the split
attribute `sample.yr` and protected attribute `sex`, matching the repository's
FLChain data and output.

### Example result snapshot

The FLChain result file contains one row per sensitive group and strategy. An
excerpt from `res/flchain_surv_results.csv` is shown below:

```csv
,intrinsic_dim,SensitiveGroup,Concordance,Integrated_Brier,Surv_Group_Fair,Stratified_Concordance,Pooled_Concordance,Samples,Model,Protected_Attribute,Run,Alpha,Strategy
0,5.1602848197151365,1,0.7517455391776571,0.08016043222651892,0.014198782776523571,0.1524057539682364,0.015221653553348258,Test,DeepSurv,sex,0,ID,Plain
1,5.511712555049433,0,0.7517455391776571,0.08016043222651892,0.014198782776523571,0.1524057539682364,0.015221653553348258,Test,DeepSurv,sex,0,ID,Plain
2,5.874885466910245,1,0.7300232738557021,0.08186919532893494,0.02100835718559688,0.11644345238095133,0.028329895857179155,Test,DeepSurv,sex,0,ID,Oversample
3,5.350719376902037,0,0.7300232738557021,0.08186919532893494,0.02100835718559688,0.11644345238095133,0.028329895857179155,Test,DeepSurv,sex,0,ID,Oversample
4,5.595553643770993,1,0.5384018619084562,0.0841171538578992,0.002853208488669856,0.05704365079369489,0.06902197438446056,Test,DeepSurv,sex,0,ID,Remove
5,5.368181704183354,0,0.5384018619084562,0.0841171538578992,0.002853208488669856,0.05704365079369489,0.06902197438446056,Test,DeepSurv,sex,0,ID,Remove
```

In this excerpt, `Run=0`, `Alpha=ID`, and `SensitiveGroup=1/0` identify the
first run, in-distribution sample, and the two groups in the protected
attribute `sex`.

The script accepts the following arguments:

| Argument | Required | Description |
| --- | --- | --- |
| `--data_name` | Yes | Dataset name: `flchain`, `support`, or `SEER_Breast` |
| `--data_path` | Yes | Path to the input CSV file |
| `--split_attribute` | Yes | Attribute used to create ID/OOD splits |
| `--protected_attribute` | Yes | Protected attribute used for fairness evaluation |
| `--result_path` | Yes | Destination CSV file |
| `--max_runs` | Yes | Number of evaluation runs |

Example dataset configurations:

```bash
# SUPPORT
python src/ModelEvals.py \
  --data_name support \
  --data_path data/support.csv \
  --split_attribute num.co \
  --protected_attribute sex \
  --result_path res/support_results.csv \
  --max_runs 10

# SEER Breast Cancer
python src/ModelEvals.py \
  --data_name SEER_Breast \
  --data_path data/SEER_Breast.csv \
  --split_attribute "T Stage" \
  --protected_attribute race \
  --result_path res/seer_results.csv \
  --max_runs 10
```

The split attribute must match one of the dataset-specific filters:
`sample.yr` for FLChain, `num.co` for SUPPORT, or `T Stage` for SEER Breast.
